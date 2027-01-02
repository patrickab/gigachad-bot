// The canvas feeds over fakes of their transports: canvases share one socket, each resumes from its own last revision.
// @vitest-environment node
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { FakeSocket, latestSocket, stubFakeSocket } from "@/__tests__/fakeSocket"
import type { CanvasAcceptedBatch } from "@/lib/domain/canvasDocument"
import type { CanvasEndpoint } from "../../api/canvases"
import type { ConnectionState } from "../connection"
import { subscribeToCanvasMutationBatches } from "../canvas"

vi.mock("../../urls", () => ({
  canvasSocketUrl: () => "ws://backend/canvases/ws",
  canvasMutationStreamUrl: (endpoint: string, sinceRevision: number) => `${endpoint}/stream?sinceRevision=${sinceRevision}`,
}))

interface SentFrame {
  type: string
  id: number
  canvasKey?: string
  sinceRevision?: number
}

const sentFrames = (socket: FakeSocket) => socket.frames as SentFrame[]

const subscriptionOf = (socket: FakeSocket, canvasKey: string) =>
  sentFrames(socket).findLast((frame) => frame.canvasKey === canvasKey)!

function sendBatch(socket: FakeSocket, canvasKey: string, revision: number): void {
  const batch: CanvasAcceptedBatch = { canvasKey, revision, mutations: [] }
  socket.receive({ type: "batch", id: subscriptionOf(socket, canvasKey).id, batch })
}

function follow(canvasKey: string, sinceRevision: number) {
  const revisions: number[] = []
  const states: ConnectionState[] = []
  const unsubscribe = subscribeToCanvasMutationBatches(
    `/canvases/${canvasKey.split("/").map(encodeURIComponent).join("/")}` as CanvasEndpoint,
    sinceRevision,
    (accepted) => revisions.push(accepted.revision),
    (state) => states.push(state),
    () => {},
  )
  return { revisions, states, unsubscribe }
}

beforeEach(() => {
  vi.useFakeTimers()
  stubFakeSocket()
  // The platform's online and focus signals listen on both, the only DOM a stream needs
  vi.stubGlobal("window", new EventTarget())
  vi.stubGlobal("document", new EventTarget())
})

afterEach(() => {
  vi.useRealTimers()
  vi.unstubAllGlobals()
})

describe("canvas mutation feeds", () => {
  it("share one socket, resume each from its own revision after a reconnect and close it with the last unsubscribe", () => {
    const board = follow("project/my board.canvas", 3)
    const notes = follow("notes.canvas", 10)
    const first = latestSocket()
    first.open()
    expect(FakeSocket.instances).toHaveLength(1)
    expect(first.frames).toMatchObject([
      { type: "subscribe", canvasKey: "project/my board.canvas", sinceRevision: 3 },
      { type: "subscribe", canvasKey: "notes.canvas", sinceRevision: 10 },
    ])
    for (const { id } of sentFrames(first)) first.receive({ type: "subscribed", id })
    sendBatch(first, "project/my board.canvas", 4)
    sendBatch(first, "notes.canvas", 11)
    sendBatch(first, "notes.canvas", 12)

    first.drop()
    vi.runOnlyPendingTimers()
    const second = latestSocket()
    second.open()
    expect(FakeSocket.instances).toHaveLength(2)
    expect(second.frames).toMatchObject([
      { canvasKey: "project/my board.canvas", sinceRevision: 4 },
      { canvasKey: "notes.canvas", sinceRevision: 12 },
    ])
    for (const { id } of sentFrames(second)) second.receive({ type: "subscribed", id })
    sendBatch(second, "notes.canvas", 12)
    sendBatch(second, "notes.canvas", 13)

    expect(board.revisions).toEqual([4])
    expect(notes.revisions).toEqual([11, 12, 13])
    expect(board.states).toEqual(["open", "reconnecting", "open"])

    board.unsubscribe()
    expect(second.isClosedByClient).toBe(false)
    expect(second.frames.at(-1)).toEqual({ type: "unsubscribe", id: subscriptionOf(second, "project/my board.canvas").id })
    notes.unsubscribe()
    expect(second.isClosedByClient).toBe(true)
  })

  it("leave a socket that fell silent together, also a canvas that joined after its last heartbeat", () => {
    const board = follow("board.canvas", 3)
    const silent = latestSocket()
    silent.open()
    silent.receive({ type: "subscribed", id: subscriptionOf(silent, "board.canvas").id })
    silent.receive({ type: "ping" })
    const notes = follow("notes.canvas", 10)
    silent.receive({ type: "subscribed", id: subscriptionOf(silent, "notes.canvas").id })

    vi.advanceTimersByTime(46_000)
    const fresh = latestSocket()
    fresh.open()
    expect(FakeSocket.instances).toHaveLength(2)
    expect(silent.isClosedByClient).toBe(true)
    expect(sentFrames(fresh).map((frame) => frame.canvasKey).sort()).toEqual(["board.canvas", "notes.canvas"])
    board.unsubscribe()
    notes.unsubscribe()
  })

  it("subscribes a refused canvas again on the same socket while the others go on", () => {
    const refused = follow("gone.canvas", 1)
    const notes = follow("notes.canvas", 0)
    const socket = latestSocket()
    socket.open()
    for (const { id } of sentFrames(socket)) socket.receive({ type: "subscribed", id })

    socket.receive({ type: "error", id: subscriptionOf(socket, "gone.canvas").id, status: 404, message: "Canvas not found" })
    sendBatch(socket, "notes.canvas", 1)
    vi.runOnlyPendingTimers()

    expect(subscriptionOf(socket, "gone.canvas")).toMatchObject({ type: "subscribe", sinceRevision: 1 })
    expect(refused.states.at(-1)).toBe("reconnecting")
    expect(notes.revisions).toEqual([1])
    expect(FakeSocket.instances).toHaveLength(1)

    refused.unsubscribe()
    notes.unsubscribe()
  })

  it("reports a resync once and follows on from the revision of the snapshot loaded then", () => {
    const revisions: number[] = []
    const onResync = vi.fn(() => {
      // The revision of the snapshot the user loads now
      subscribe(40)
    })
    let unsubscribe = () => {}
    function subscribe(sinceRevision: number): void {
      unsubscribe = subscribeToCanvasMutationBatches(
        "/canvases/board.canvas" as CanvasEndpoint, sinceRevision, (batch) => revisions.push(batch.revision), () => {}, onResync,
      )
    }
    subscribe(3)
    const first = latestSocket()
    first.open()
    const refused = subscriptionOf(first, "board.canvas")
    first.receive({ type: "subscribed", id: refused.id })

    first.receive({ type: "resync", id: refused.id })
    first.receive({ type: "resync", id: refused.id })
    vi.runOnlyPendingTimers()
    const second = latestSocket()
    second.open()
    second.receive({ type: "subscribed", id: subscriptionOf(second, "board.canvas").id })
    sendBatch(second, "board.canvas", 41)

    expect(onResync).toHaveBeenCalledTimes(1)
    expect(second.frames).toMatchObject([{ type: "subscribe", canvasKey: "board.canvas", sinceRevision: 40 }])
    expect(revisions).toEqual([41])
    unsubscribe()
  })

  it("ends a share link's SSE stream on a resync and reports it once", () => {
    const listeners = new Map<string, () => void>()
    const close = vi.fn()
    vi.stubGlobal(
      "EventSource",
      class {
        close = close
        addEventListener(event: string, listener: () => void) {
          listeners.set(event, listener)
        }
      },
    )
    const onResync = vi.fn()
    subscribeToCanvasMutationBatches("/shared/secret/canvas" as CanvasEndpoint, 2, () => {}, () => {}, onResync)

    listeners.get("resync")!()
    listeners.get("resync")!()
    vi.runOnlyPendingTimers()

    expect(onResync).toHaveBeenCalledTimes(1)
    expect(close).toHaveBeenCalledTimes(1)
  })

  it("follows a share link's canvas by SSE", () => {
    const sources: { url: string; close: () => void }[] = []
    vi.stubGlobal(
      "EventSource",
      class {
        close = vi.fn()
        addEventListener() {}
        constructor(readonly url: string) {
          sources.push(this)
        }
      },
    )

    const unsubscribe = subscribeToCanvasMutationBatches("/shared/secret/canvas" as CanvasEndpoint, 2, () => {}, () => {}, () => {})

    expect(sources.map((source) => source.url)).toEqual(["/shared/secret/canvas/stream?sinceRevision=2"])
    expect(FakeSocket.instances).toHaveLength(0)
    unsubscribe()
    expect(sources[0]!.close).toHaveBeenCalled()
  })
})
