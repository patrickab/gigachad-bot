// A thread's checkpoints against a fake backend: `turn.ended` re-reads checkpoints,
// `removeTurn` re-reads the thread before it resolves and changes nothing in a dry run; items are read once the
// subscription stands. A shown view has the rest of a long transcript loaded.
import { act, renderHook } from "@testing-library/react"
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest"
import type { Checkpoint, EngineEvent, ThreadSummary, TranscriptItem, TurnId } from "@/lib/domain/threads"
import { dropRestingThreads, errorLine, liveThread } from "@/lib/client"
import { useThread, useThreadActions, useWholeTranscript } from "../useThread"

/** An engine event without the fields the fake socket fills in. */
type EventBody = EngineEvent extends infer Event ? (Event extends unknown ? Omit<Event, "cursor" | "session" | "at"> : never) : never

let cursor = 0

/** The backend's end of the page's socket. */
class FakeSocket {
  static OPEN = 1
  static instances: FakeSocket[] = []
  static isHoldingSubscribed = false
  readyState = 0
  onopen: (() => void) | null = null
  onmessage: ((message: { data: string }) => void) | null = null
  onclose: ((event: { reason: string }) => void) | null = null

  constructor() {
    FakeSocket.instances.push(this)
  }

  send(data: string) {
    const { type, threadId, cursor } = JSON.parse(data)
    const isAnswered = type === "subscribe" && !FakeSocket.isHoldingSubscribed
    if (isAnswered) this.confirm(threadId, cursor !== undefined)
  }

  /** The subscription stands. */
  confirm(threadId: string, resumed = false) {
    act(() => this.onmessage?.({ data: JSON.stringify({ type: "subscribed", threadId, resumed }) }))
  }

  close() {}

  open() {
    this.readyState = FakeSocket.OPEN
    act(() => this.onopen?.())
  }

  emit(threadId: string, event: EventBody) {
    cursor += 1
    const frame = { type: "event", threadId, event: { ...event, cursor: `c${cursor}`, session: threadId, at } }
    act(() => this.onmessage?.({ data: JSON.stringify(frame) }))
  }
}

const at = "2026-01-01T00:00:00Z"

function user(id: string, turn: string): TranscriptItem {
  return { id, turn, at, type: "user", content: [{ type: "text", text: id }] }
}

function assistant(id: string, turn: string): TranscriptItem {
  return { id, turn, at, type: "assistant", text: id }
}

function checkpoint(turn: string): Checkpoint {
  return { id: `cp-${turn}`, turn, at }
}

function summary(threadId: string): ThreadSummary {
  return {
    threadId, title: null, cwd: "/w", harness: "pi", model: { harness: "pi", model: "m", thinking: null }, role: null,
    createdAt: at, updatedAt: at, status: "idle", archived: false, pinned: false, isReadOnly: false, parentThreadId: null, imported: null,
  }
}

/** The backend's persisted thread state. */
const persisted = new Map<string, { items: TranscriptItem[]; checkpoints: Checkpoint[]; earlier?: { before: string; toolNames: string[] } }>()
/** The threads whose items were requested, and what each such answer waits for. */
const itemReads: string[] = []
let itemsAnswer = Promise.resolve()

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(body === null ? null : JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } })
}

/** Drop `turn` and the later ones, unless a dry run; answers the dropped turns. */
function removeTurn(threadId: string, { turn, dryRun }: { turn: TurnId; dryRun: boolean }): TurnId[] {
  const thread = persisted.get(threadId)!
  const turns = [...new Set(thread.items.map((item) => item.turn))]
  const droppedTurns = turns.slice(turns.indexOf(turn))
  if (!dryRun) thread.items = thread.items.filter((item) => !droppedTurns.includes(item.turn))
  return droppedTurns
}

async function fakeFetch(input: RequestInfo | URL, init?: RequestInit): Promise<Response> {
  const path = new URL(String(input)).pathname
  const [, threadId, rest = ""] = path.match(/\/threads\/([^/]+)(\/[a-z-]+)?$/) ?? []
  const thread = threadId ? persisted.get(threadId) : undefined
  if (!thread) throw new Error(`Unexpected request ${path}`)
  switch (rest) {
    case "":
      return jsonResponse(summary(threadId))
    case "/items": {
      itemReads.push(threadId)
      const items = [...thread.items]
      await itemsAnswer
      return jsonResponse({ items, earlier: thread.earlier ?? null })
    }
    case "/checkpoints":
      return jsonResponse(thread.checkpoints)
    case "/pending":
      return jsonResponse([])
    case "/tool-status":
      return jsonResponse({ lines: [] })
    case "/remove-turn":
      return jsonResponse({ droppedTurns: removeTurn(threadId, JSON.parse(String(init?.body))) })
    case "/ui-parts":
      return jsonResponse({ parts: [] })
  }
  throw new Error(`Unexpected request ${path}`)
}

function socket(): FakeSocket {
  const current = FakeSocket.instances.at(-1)!
  if (current.readyState !== FakeSocket.OPEN) current.open()
  return current
}

function checkpointIdsOf(view: { current: ReturnType<typeof useThread> }) {
  const { items, streaming } = view.current.transcript
  return [...items, ...(streaming ? [streaming] : [])].map((item) => [item.itemId, item.checkpointId])
}

const unmounts: (() => void)[] = []

function mountThread(threadId: string) {
  const { result, unmount } = renderHook(() => useThread(threadId))
  unmounts.push(unmount)
  socket()
  return result
}

beforeAll(() => {
  vi.stubGlobal("WebSocket", FakeSocket)
  vi.stubGlobal("fetch", vi.fn(fakeFetch))
})

afterEach(() => {
  unmounts.splice(0).forEach((unmount) => unmount())
  dropRestingThreads()
  persisted.clear()
  FakeSocket.isHoldingSubscribed = false
  itemReads.length = 0
  itemsAnswer = Promise.resolve()
})

describe("opening a thread while its agent works", () => {
  it("reads the items once the subscription stands and applies what streams meanwhile, each item once", async () => {
    persisted.set("op", { items: [user("u1", "t1")], checkpoints: [] })
    FakeSocket.isHoldingSubscribed = true
    const view = mountThread("op")
    const itemIds = () => view.current.transcript.items.map(({ itemId }) => itemId)
    persisted.get("op")!.items.push(assistant("a1", "t1"))
    expect(itemReads).toEqual([])

    let answerItems = () => {}
    itemsAnswer = new Promise((resolve) => { answerItems = resolve })
    persisted.get("op")!.items.push(assistant("a2", "t1"))
    socket().confirm("op")
    await vi.waitFor(() => expect(itemReads).toEqual(["op"]))
    socket().emit("op", { type: "item.added", item: assistant("a2", "t1") })
    socket().emit("op", { type: "item.added", item: assistant("a3", "t1") })
    answerItems()

    await vi.waitFor(() => expect(itemIds()).toEqual(["u1", "a1", "a2", "a3"]))
  })
})

describe("going back to a thread", () => {
  async function openAndLeave(threadId: string) {
    persisted.set(threadId, { items: [user("u1", "t1")], checkpoints: [] })
    const view = mountThread(threadId)
    await vi.waitFor(() => expect(view.current.transcript.items).toHaveLength(1))
    unmounts.pop()!()
  }

  it("shows it at once, with what arrived meanwhile and without a read", async () => {
    await openAndLeave("back")
    socket().emit("back", { type: "item.added", item: assistant("a1", "t1") })
    await vi.waitFor(() => expect(liveThread("back").store.get().thread.transcript.items).toHaveLength(2))
    const view = mountThread("back")
    expect(view.current.transcript.items.map(({ itemId }) => itemId)).toEqual(["u1", "a1"])
    expect(itemReads).toEqual(["back"])
  })

  it("keeps only the threads left last", async () => {
    for (const threadId of ["r1", "r2", "r3", "r4", "r5"]) await openAndLeave(threadId)
    expect(liveThread("r1").store.get().isLoaded).toBe(false)
    expect(liveThread("r2").store.get().isLoaded).toBe(true)
  })

  it("drops one whose subscription failed instead of subscribing it again", async () => {
    await openAndLeave("failed")
    vi.useFakeTimers()
    try {
      const send = vi.spyOn(FakeSocket.prototype, "send")
      act(() => socket().onmessage?.({ data: JSON.stringify({ type: "error", threadId: "failed", status: 503, message: "down" }) }))
      vi.advanceTimersByTime(10_000)
      expect(liveThread("failed").store.get().isLoaded).toBe(false)
      expect(send.mock.calls.map(([data]) => JSON.parse(data).type)).toEqual(["unsubscribe"])
    } finally {
      vi.useRealTimers()
      vi.restoreAllMocks()
    }
  })

  it("reads one anew after a read of it failed while it rested", async () => {
    await openAndLeave("missed")
    act(() => liveThread("missed").store.set({ ...liveThread("missed").store.get(), error: "down" }))
    const view = mountThread("missed")
    await vi.waitFor(() => expect(itemReads).toEqual(["missed", "missed"]))
    await vi.waitFor(() => expect(view.current.transcript.items).toHaveLength(1))
    expect(liveThread("missed").store.get().error).toBeNull()
  })
})

describe("a live thread's checkpoints", () => {
  it("gives the new turn's items their checkpointId once turn.ended arrives", async () => {
    persisted.set("te", { items: [user("u1", "t1")], checkpoints: [checkpoint("t1")] })
    const view = mountThread("te")
    await vi.waitFor(() => expect(checkpointIdsOf(view)).toEqual([["u1", "cp-t1"]]))

    socket().emit("te", { type: "turn.started", turn: "t2" })
    socket().emit("te", { type: "item.added", item: user("u2", "t2") })
    socket().emit("te", { type: "item.added", item: assistant("a2", "t2") })
    await vi.waitFor(() => expect(checkpointIdsOf(view)).toEqual([["u1", "cp-t1"], ["u2", undefined], ["a2", undefined]]))

    persisted.get("te")!.checkpoints.push(checkpoint("t2"))
    socket().emit("te", { type: "turn.ended", turn: "t2", result: { status: "completed", usage: null } })

    await vi.waitFor(() => expect(checkpointIdsOf(view)).toEqual([["u1", "cp-t1"], ["u2", "cp-t2"], ["a2", "cp-t2"]]))
  })
})

describe("a live thread's revision", () => {
  it("goes up on load and on turn.ended, not on other events", async () => {
    persisted.set("rv", { items: [user("u1", "t1")], checkpoints: [checkpoint("t1")] })
    const view = mountThread("rv")
    const revision = () => liveThread("rv").store.get().revision
    await vi.waitFor(() => expect(checkpointIdsOf(view)).toEqual([["u1", "cp-t1"]]))
    const loadedRevision = revision()
    expect(loadedRevision).toBeGreaterThan(0)

    socket().emit("rv", { type: "turn.started", turn: "t2" })
    socket().emit("rv", { type: "item.added", item: assistant("a2", "t2") })
    await vi.waitFor(() => expect(checkpointIdsOf(view).map(([itemId]) => itemId)).toContain("a2"))
    expect(revision()).toBe(loadedRevision)

    socket().emit("rv", { type: "turn.ended", turn: "t2", result: { status: "completed", usage: null } })
    await vi.waitFor(() => expect(revision()).toBe(loadedRevision + 1))
  })
})

describe("useWholeTranscript", () => {
  it("loads the rest while shown, again after a reload, and stops once hidden or complete", async () => {
    persisted.set("wt", { items: [user("u2", "t2")], checkpoints: [], earlier: { before: "u2", toolNames: [] } })
    const live = liveThread("wt")
    const stop = vi.fn()
    const load = vi.spyOn(live, "loadInBackground").mockReturnValue(stop)
    const { result, rerender, unmount } = renderHook(({ isShown }) => useWholeTranscript("wt", isShown), { initialProps: { isShown: false } })
    if (socket().readyState !== FakeSocket.OPEN) socket().open()
    await vi.waitFor(() => expect(result.current).toBe(true))
    expect(load).not.toHaveBeenCalled()

    rerender({ isShown: true })
    expect(load).toHaveBeenCalledTimes(1)
    await act(() => live.reread())
    expect([load.mock.calls.length, stop.mock.calls.length]).toEqual([2, 1])
    rerender({ isShown: false })
    expect([load.mock.calls.length, stop.mock.calls.length]).toEqual([2, 2])

    persisted.get("wt")!.earlier = undefined
    await act(() => live.reread())
    rerender({ isShown: true })
    expect(result.current).toBe(false)
    expect(load).toHaveBeenCalledTimes(2)
    unmount()
  })
})

describe("removeTurn", () => {
  it("re-reads the thread before a non-dry run resolves; a dry run changes nothing", async () => {
    persisted.set("rt", { items: [assistant("a1", "t1"), assistant("a2", "t2"), assistant("a3", "t3")], checkpoints: [] })
    const live = liveThread("rt")
    unmounts.push(live.attach())
    socket()
    const itemIds = () => live.store.get().thread.transcript.items.map(({ itemId }) => itemId)
    await vi.waitFor(() => expect(itemIds()).toEqual(["a1", "a2", "a3"]))
    const { result: actions } = renderHook(() => useThreadActions("rt"))

    // Awaited without `act`, which would also flush a re-read that `removeTurn` did not wait for
    expect(await actions.current.removeTurn("t2", { dryRun: true })).toEqual(["t2", "t3"])
    expect(itemIds()).toEqual(["a1", "a2", "a3"])

    expect(await actions.current.removeTurn("t2", { restoreFiles: false })).toEqual(["t2", "t3"])
    expect(itemIds()).toEqual(["a1"])
  })

  it("has a thread left before the removal answered read again when it comes back", async () => {
    persisted.set("rr", { items: [assistant("a1", "t1"), assistant("a2", "t2")], checkpoints: [] })
    const view = mountThread("rr")
    await vi.waitFor(() => expect(view.current.transcript.items).toHaveLength(2))
    const { result: actions } = renderHook(() => useThreadActions("rr"))
    unmounts.pop()!()

    await actions.current.removeTurn("t2", { restoreFiles: false })

    const back = mountThread("rr")
    await vi.waitFor(() => expect(back.current.transcript.items.map(({ itemId }) => itemId)).toEqual(["a1"]))
  })
})

describe("errorLine", () => {
  it.each([
    ["collapses whitespace and newlines", "  failed\n\n  at   line 3\t ", "failed at line 3"],
    ["keeps a message of the maximum length", "x".repeat(160), "x".repeat(160)],
    ["cuts a longer message with an ellipsis", "x".repeat(161), `${"x".repeat(159)}…`],
    ["cuts a long URL", `GET https://host/${"a".repeat(300)}`, `GET https://host/${"a".repeat(142)}…`],
  ])("%s", (_name, message, expected) => {
    expect(errorLine(message)).toBe(expected)
  })
})
