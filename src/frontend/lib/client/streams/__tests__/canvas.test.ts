// The canvas mutation stream against a fake event source: it resumes from the last revision without repeating a batch.
// @vitest-environment node
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import type { CanvasAcceptedBatch } from "@/lib/domain/canvasDocument"
import type { CanvasEndpoint } from "../../api/canvases"
import type { ConnectionState } from "../connection"
import { subscribeToCanvasMutationBatches } from "../canvas"

class FakeEventSource {
  static instances: FakeEventSource[] = []
  readonly handlers = new Map<string, (message: MessageEvent<string>) => void>()
  onopen: (() => void) | null = null
  onerror: (() => void) | null = null
  closed = false

  constructor(readonly url: string) {
    FakeEventSource.instances.push(this)
  }

  addEventListener(name: string, handler: (message: MessageEvent<string>) => void): void {
    this.handlers.set(name, handler)
  }

  emit(name: string, data: unknown): void {
    this.handlers.get(name)?.({ data: JSON.stringify(data) } as MessageEvent<string>)
  }

  close(): void {
    this.closed = true
  }
}

const ENDPOINT = "/canvases/project/board.canvas" as CanvasEndpoint
const batch = (revision: number): CanvasAcceptedBatch => ({ canvasKey: "project/board.canvas", revision, mutations: [] })
const latestSource = () => FakeEventSource.instances[FakeEventSource.instances.length - 1]!

beforeEach(() => {
  FakeEventSource.instances = []
  vi.useFakeTimers()
  vi.stubGlobal("EventSource", FakeEventSource)
  // The platform's online and focus signals listen on both, the only DOM a stream needs
  vi.stubGlobal("window", new EventTarget())
  vi.stubGlobal("document", new EventTarget())
})

afterEach(() => {
  vi.useRealTimers()
  vi.unstubAllGlobals()
})

describe("canvas mutation stream", () => {
  it("resumes from the last delivered revision after a drop and never delivers a batch at or below it", () => {
    const received: number[] = []
    const states: ConnectionState[] = []
    const unsubscribe = subscribeToCanvasMutationBatches(
      ENDPOINT, 3, (accepted) => received.push(accepted.revision), (state) => states.push(state),
    )

    const first = latestSource()
    expect(first.url).toMatch(/\/stream\?sinceRevision=3$/)
    first.onopen?.()
    first.emit("batch", batch(2))
    first.emit("batch", batch(4))
    first.emit("batch", batch(5))

    first.onerror?.()
    expect(first.closed).toBe(true)
    vi.runOnlyPendingTimers()
    const second = latestSource()
    expect(second.url).toMatch(/\/stream\?sinceRevision=5$/)
    second.onopen?.()
    second.emit("batch", batch(5))
    second.emit("batch", batch(6))

    expect(received).toEqual([4, 5, 6])
    expect(states).toEqual(["open", "reconnecting", "open"])

    unsubscribe()
    expect(second.closed).toBe(true)
  })
})
