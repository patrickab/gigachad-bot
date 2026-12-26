// A thread's usage readout against a fake backend: ended turns join the sums once, without a further `/usage` read.
import { act, renderHook, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, onTestFinished, vi } from "vitest"
import { liveThread } from "@/lib/client"
import type { EngineEvent, ThreadUsage, TurnResult } from "@/lib/domain/threads"
import { useThreadUsage } from "../threadUsage"

/** An engine event without the fields the fake socket fills in. */
type EventBody = EngineEvent extends infer Event ? (Event extends unknown ? Omit<Event, "cursor" | "session" | "at"> : never) : never

const AT = "2026-01-01T00:00:00Z"
const READ_USAGE: ThreadUsage = { inputTokens: 100, outputTokens: 10, cacheReadTokens: 50, cacheWriteTokens: 5, costUsd: null }
const TURN_USAGE: ThreadUsage = { inputTokens: 1, outputTokens: 2, cacheReadTokens: 3, cacheWriteTokens: 4, costUsd: 0.5 }
const SUMMED_USAGE: ThreadUsage = { inputTokens: 101, outputTokens: 12, cacheReadTokens: 53, cacheWriteTokens: 9, costUsd: 0.5 }
const COMPLETED: TurnResult = { status: "completed", usage: TURN_USAGE }

let threadCount = 0
let threadId = ""
let cursor = 0
/** What the backend answers `/usage` with, and how often it was asked. */
let backendUsage = READ_USAGE
let usageReads = 0

/** The backend's end of the page's socket. */
class FakeSocket {
  static OPEN = 1
  static instances: FakeSocket[] = []
  readyState = 0
  onopen: (() => void) | null = null
  onmessage: ((message: { data: string }) => void) | null = null
  onclose: (() => void) | null = null

  constructor() {
    FakeSocket.instances.push(this)
  }

  send(data: string) {
    const { type, threadId, cursor } = JSON.parse(data)
    const answer = { type: "subscribed", threadId, resumed: cursor !== undefined }
    if (type === "subscribe") act(() => this.onmessage?.({ data: JSON.stringify(answer) }))
  }

  close() {}
}

/** The page's newest socket, opened. */
function socket(): FakeSocket {
  const newest = FakeSocket.instances.at(-1)!
  if (newest.readyState !== FakeSocket.OPEN) {
    newest.readyState = FakeSocket.OPEN
    act(() => newest.onopen?.())
  }
  return newest
}

function emit(event: EventBody) {
  cursor += 1
  const frame = { type: "event", threadId, event: { ...event, cursor: `c${cursor}`, session: threadId, at: AT } }
  act(() => socket().onmessage?.({ data: JSON.stringify(frame) }))
}

function summary() {
  return {
    threadId, title: null, cwd: "/w", harness: "pi", model: { harness: "pi", model: "m", thinking: null }, role: null,
    createdAt: AT, updatedAt: AT, status: "idle", archived: false, pinned: false, parentThreadId: null, imported: null,
  }
}

function answerOf(route: string): unknown {
  switch (route) {
    case "": return summary()
    case "/items": return { items: [] }
    case "/ui-parts": return { parts: [] }
    case "/tool-status": return { lines: [] }
    case "/usage":
      usageReads += 1
      return backendUsage
    default: return []
  }
}

async function fakeFetch(input: RequestInfo | URL): Promise<Response> {
  const route = new URL(String(input)).pathname.replace(/^.*\/threads\/[^/]+/, "")
  return new Response(JSON.stringify(answerOf(route)), { headers: { "Content-Type": "application/json" } })
}

beforeEach(() => {
  vi.stubGlobal("WebSocket", FakeSocket)
  vi.stubGlobal("fetch", fakeFetch)
  threadCount += 1
  threadId = `usage-${threadCount}`
  backendUsage = READ_USAGE
  usageReads = 0
})

afterEach(() => vi.unstubAllGlobals())

const mountReadout = () => renderHook(() => useThreadUsage(threadId))
const usageReadCount = () => usageReads
const endTurn = (result: TurnResult) => emit({ type: "turn.ended", turn: "t2", result })
const waitForLoad = () => waitFor(() => expect(liveThread(threadId).store.get().isLoaded).toBe(true))

async function mountLoadedReadout() {
  const readout = mountReadout()
  socket()
  await waitForLoad()
  await waitFor(() => expect(readout.result.current.usage).toEqual(READ_USAGE))
  return readout
}

/** Hold back the answer of the next `/usage` request, computed when it was sent; returns its release. */
function holdNextUsageAnswer(): () => void {
  const { promise: released, resolve: release } = Promise.withResolvers<void>()
  let isHeld = false
  vi.stubGlobal("fetch", async (input: RequestInfo | URL) => {
    const answer = await fakeFetch(input)
    if (isHeld || !String(input).endsWith(`/${threadId}/usage`)) return answer
    isHeld = true
    await released
    return answer
  })
  return release
}

describe("useThreadUsage", () => {
  it("adds a completed turn once with two readouts mounted, without a further request", async () => {
    const first = await mountLoadedReadout()
    const second = mountReadout()
    await waitFor(() => expect(usageReadCount()).toBe(2))
    await act(async () => { await new Promise((resolve) => setTimeout(resolve)) })

    endTurn(COMPLETED)

    expect(first.result.current.usage).toEqual(SUMMED_USAGE)
    expect(second.result.current.usage).toEqual(SUMMED_USAGE)
    // The turn's batch is applied too: nothing reads the sums on it
    await waitFor(() => expect(liveThread(threadId).store.get().revision).toBe(2))
    expect(usageReadCount()).toBe(2)
  })

  it.each<[string, TurnResult]>([
    ["an interrupted turn", { status: "interrupted" }],
    ["a failed turn", { status: "failed", reason: "error", message: "boom" }],
    ["a completed turn without usage", { status: "completed", usage: null }],
  ])("keeps the sums on %s", async (_name, result) => {
    const readout = await mountLoadedReadout()

    endTurn(result)

    await waitFor(() => expect(liveThread(threadId).store.get().revision).toBe(2))
    expect(readout.result.current.usage).toEqual(READ_USAGE)
    expect(usageReadCount()).toBe(1)
  })

  it("ends in the backend's sums when a turn ends while the first read is under way", async () => {
    const releaseAnswer = holdNextUsageAnswer()
    const readout = mountReadout()
    socket()
    await waitFor(() => expect(usageReadCount()).toBe(1))

    backendUsage = SUMMED_USAGE
    endTurn(COMPLETED)
    expect(readout.result.current.usage).toBeNull()
    releaseAnswer()

    await waitFor(() => expect(readout.result.current.usage).toEqual(SUMMED_USAGE))
    expect(usageReadCount()).toBe(2)
  })

  it("does not add a turn that ended during a reload to the sums read after it", async () => {
    const readout = await mountLoadedReadout()
    backendUsage = SUMMED_USAGE

    let reread = Promise.resolve()
    act(() => { reread = liveThread(threadId).reread() })
    endTurn(COMPLETED)
    await act(() => reread)

    await waitFor(() => expect(usageReadCount()).toBe(2))
    await waitFor(() => expect(liveThread(threadId).store.get().revision).toBeGreaterThan(1))
    expect(readout.result.current.usage).toEqual(SUMMED_USAGE)
  })

  it("reads the sums again after a reread of the thread", async () => {
    const readout = await mountLoadedReadout()
    const usageAfterRewind = { ...READ_USAGE, inputTokens: 40 }
    backendUsage = usageAfterRewind

    await act(() => liveThread(threadId).reread())

    await waitFor(() => expect(readout.result.current.usage).toEqual(usageAfterRewind))
    expect(usageReadCount()).toBe(2)
  })

  it("does not count a turn replayed after a reconnect twice when a read already holds it", async () => {
    const readout = await mountLoadedReadout()
    emit({ type: "turn.started", turn: "t2" })
    const dropped = socket()
    // The page reconnects after a delay: its timer waits until the other readout's read is in
    vi.useFakeTimers({ toFake: ["setTimeout"] })
    onTestFinished(() => { vi.useRealTimers() })
    act(() => dropped.onclose?.())
    backendUsage = SUMMED_USAGE
    mountReadout()
    await vi.waitFor(() => expect(readout.result.current.usage).toEqual(SUMMED_USAGE))
    act(() => { vi.runOnlyPendingTimers() })
    vi.useRealTimers()
    expect(socket()).not.toBe(dropped)
    endTurn(COMPLETED)

    await waitFor(() => expect(usageReadCount()).toBe(3))
    await waitFor(() => expect(liveThread(threadId).store.get().revision).toBe(2))
    expect(readout.result.current.usage).toEqual(SUMMED_USAGE)
  })
})
