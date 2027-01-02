// An open thread as its views see it: loading, the rest of its transcript, resting after the last view closed,
// revision and removed turns.
import { act, renderHook } from "@testing-library/react"
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest"
import { addThread, backend, holdAnswers, installFakeThreadBackend, resetFakeThreadBackend, socket, threadReads } from "@/__tests__/threadBackend"
import { assistantItem, AT, userItem } from "@/__tests__/threadFixtures"
import { errorLine, liveThread, type LiveThreadState } from "@/lib/client"
import type { ThreadServerFrame } from "@/lib/domain/threads"
import { useThreadActions, useThreadSelector, useWholeTranscript } from "../useThread"

const user = (id: string, turn: string) => userItem(id, turn, id)
const assistant = (id: string, turn: string) => assistantItem(id, turn, id)

const transcriptOf = (state: LiveThreadState) => state.thread.transcript

function itemIdsOf(view: { current: ReturnType<typeof transcriptOf> }) {
  const { items, streaming } = view.current
  return [...items, ...(streaming ? [streaming] : [])].map((item) => item.itemId)
}

const unmounts: (() => void)[] = []

function mountThread(threadId: string) {
  const { result, unmount } = renderHook(() => useThreadSelector(threadId, transcriptOf))
  unmounts.push(unmount)
  socket()
  return result
}

beforeAll(() => installFakeThreadBackend())

afterEach(() => {
  unmounts.splice(0).forEach((unmount) => unmount())
  resetFakeThreadBackend()
})

describe("opening a thread while its agent works", () => {
  it("reads the items once the subscription stands and applies what streams meanwhile, each item once", async () => {
    const thread = addThread("op", { items: [user("u1", "t1")] })
    backend.areSubscriptionsHeld = true
    const view = mountThread("op")
    const itemIds = () => view.current.items.map(({ itemId }) => itemId)
    thread.items.push(assistant("a1", "t1"))
    expect(threadReads("/items")).toEqual([])

    const answerItems = holdAnswers("GET /items")
    thread.items.push(assistant("a2", "t1"))
    socket().confirm("op")
    await vi.waitFor(() => expect(threadReads("/items")).toEqual(["op"]))
    socket().emit("op", { type: "item.added", item: assistant("a2", "t1") })
    socket().emit("op", { type: "item.added", item: assistant("a3", "t1") })
    answerItems()

    await vi.waitFor(() => expect(itemIds()).toEqual(["u1", "a1", "a2", "a3"]))
  })
})

describe("going back to a thread", () => {
  async function openAndLeave(threadId: string) {
    addThread(threadId, { items: [user("u1", "t1")] })
    const view = mountThread(threadId)
    await vi.waitFor(() => expect(view.current.items).toHaveLength(1))
    unmounts.pop()!()
  }

  it("shows it at once, with what arrived meanwhile and without a read", async () => {
    await openAndLeave("back")
    socket().emit("back", { type: "item.added", item: assistant("a1", "t1") })
    await vi.waitFor(() => expect(liveThread("back").store.get().thread.transcript.items).toHaveLength(2))
    const view = mountThread("back")
    expect(view.current.items.map(({ itemId }) => itemId)).toEqual(["u1", "a1"])
    expect(threadReads("/items")).toEqual(["back"])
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
      // The client closes it while the time passes
      const connection = socket()
      const sentBefore = connection.frames.length
      connection.frame({ type: "error", threadId: "failed", status: 503, message: "down" })
      vi.advanceTimersByTime(10_000)
      expect(liveThread("failed").store.get().isLoaded).toBe(false)
      expect(connection.frames.slice(sentBefore)).toEqual([{ type: "unsubscribe", threadId: "failed" }])
    } finally {
      vi.useRealTimers()
    }
  })

  it("reads one anew after a read of it failed while it rested", async () => {
    await openAndLeave("missed")
    act(() => liveThread("missed").store.set({ ...liveThread("missed").store.get(), error: "down" }))
    const view = mountThread("missed")
    await vi.waitFor(() => expect(threadReads("/items")).toEqual(["missed", "missed"]))
    await vi.waitFor(() => expect(view.current.items).toHaveLength(1))
    expect(liveThread("missed").store.get().error).toBeNull()
  })
})

describe("a failed background refresh", () => {
  it.each<[string, string, ThreadServerFrame]>([
    ["summary", "GET ", { type: "threads_changed", threadIds: ["bg"] }],
    ["UI parts", "GET /ui-parts", { type: "ui_parts_changed", threadId: "bg" }],
    ["tool status", "GET /tool-status", { type: "tool_status_changed", threadId: "bg" }],
  ])("of the %s shows its error until the next one succeeds", async (_read, route, notice) => {
    addThread("bg", { items: [user("u1", "t1")] })
    const view = mountThread("bg")
    await vi.waitFor(() => expect(view.current.items).toHaveLength(1))
    const error = () => liveThread("bg").store.get().error

    backend.answers.set(route, () => Response.json({ detail: "down" }, { status: 503 }))
    socket().frame(notice)
    await vi.waitFor(() => expect(error()).not.toBeNull())

    backend.answers.delete(route)
    socket().frame(notice)
    await vi.waitFor(() => expect(error()).toBeNull())
  })
})

describe("a live thread's revision", () => {
  it("goes up on load and on turn.ended, not on other events", async () => {
    addThread("rv", { items: [user("u1", "t1")] })
    const view = mountThread("rv")
    const revision = () => liveThread("rv").store.get().revision
    await vi.waitFor(() => expect(itemIdsOf(view)).toEqual(["u1"]))
    const loadedRevision = revision()
    expect(loadedRevision).toBeGreaterThan(0)

    socket().emit("rv", { type: "turn.started", turn: "t2" })
    socket().emit("rv", { type: "item.added", item: assistant("a2", "t2") })
    await vi.waitFor(() => expect(itemIdsOf(view)).toContain("a2"))
    expect(revision()).toBe(loadedRevision)

    socket().emit("rv", { type: "turn.ended", turn: "t2", result: { status: "completed", usage: null } })
    await vi.waitFor(() => expect(revision()).toBe(loadedRevision + 1))
  })
})

describe("useWholeTranscript", () => {
  it("loads the rest while shown, again after a reload, and stops once hidden or complete", async () => {
    const thread = addThread("wt", { items: [user("u1", "t1"), user("u2", "t2")], pageSize: 1 })
    const live = liveThread("wt")
    const stop = vi.fn()
    const load = vi.spyOn(live, "loadInBackground").mockReturnValue(stop)
    const { result, rerender, unmount } = renderHook(({ isShown }) => useWholeTranscript("wt", isShown), { initialProps: { isShown: false } })
    socket()
    await vi.waitFor(() => expect(result.current).toBe(true))
    expect(load).not.toHaveBeenCalled()

    rerender({ isShown: true })
    expect(load).toHaveBeenCalledTimes(1)
    await act(() => live.reread())
    expect([load.mock.calls.length, stop.mock.calls.length]).toEqual([2, 1])
    rerender({ isShown: false })
    expect([load.mock.calls.length, stop.mock.calls.length]).toEqual([2, 2])

    thread.pageSize = undefined
    await act(() => live.reread())
    rerender({ isShown: true })
    expect(result.current).toBe(false)
    expect(load).toHaveBeenCalledTimes(2)
    unmount()
  })
})

describe("the rest of an opened thread's transcript", () => {
  const frames = new Map<number, FrameRequestCallback>()
  let isPageHidden = false

  /** Run the callbacks of the next frame, before which the one before it is painted. */
  const nextFrame = () => {
    const callbacks = [...frames.values()]
    frames.clear()
    act(() => callbacks.forEach((callback) => callback(performance.now())))
  }

  beforeEach(() => {
    let frameCount = 0
    isPageHidden = false
    vi.spyOn(document, "hidden", "get").mockImplementation(() => isPageHidden)
    vi.spyOn(window, "requestAnimationFrame").mockImplementation((callback) => {
      frames.set(++frameCount, callback)
      return frameCount
    })
    vi.spyOn(window, "cancelAnimationFrame").mockImplementation((frame) => { frames.delete(frame) })
  })

  afterEach(() => {
    frames.clear()
    vi.restoreAllMocks()
  })

  /** Show a thread of two turns, whose newest page holds the last one, up to its first content. */
  async function openUnpainted(threadId: string) {
    addThread(threadId, { items: [user("u1", "t1"), user("u2", "t2")], pageSize: 1 })
    const { result, unmount } = renderHook(() => {
      const isPartMissing = useWholeTranscript(threadId)
      return { isPartMissing, transcript: useThreadSelector(threadId, transcriptOf) }
    })
    unmounts.push(unmount)
    socket()
    await vi.waitFor(() => expect(result.current.isPartMissing).toBe(true))
    expect(threadReads("/items")).toEqual([threadId])
    return result
  }

  it("is read once the first content is painted, without a further wait", async () => {
    const view = await openUnpainted("rest")
    nextFrame()
    expect(threadReads("/items")).toEqual(["rest"])
    nextFrame()
    expect(threadReads("/items")).toEqual(["rest", "rest"])
    await vi.waitFor(() => expect(view.current.transcript.items.map(({ itemId }) => itemId)).toEqual(["u1", "u2"]))
  })

  it("is not read for a thread left before that", async () => {
    await openUnpainted("passed")
    nextFrame()
    unmounts.pop()!()
    nextFrame()
    expect(threadReads("/items")).toEqual(["passed"])
  })

  it("is read on a page out of view only once it is seen", async () => {
    await openUnpainted("unseen")
    nextFrame()
    isPageHidden = true
    nextFrame()
    expect(threadReads("/items")).toEqual(["unseen"])

    isPageHidden = false
    act(() => { window.dispatchEvent(new Event("focus")) })
    expect(threadReads("/items")).toEqual(["unseen", "unseen"])
  })
})

describe("removeTurn", () => {
  it("re-reads the thread before it resolves", async () => {
    addThread("rt", { items: [assistant("a1", "t1"), assistant("a2", "t2"), assistant("a3", "t3")] })
    const live = liveThread("rt")
    unmounts.push(live.attach())
    socket()
    const itemIds = () => live.store.get().thread.transcript.items.map(({ itemId }) => itemId)
    await vi.waitFor(() => expect(itemIds()).toEqual(["a1", "a2", "a3"]))
    const { result: actions } = renderHook(() => useThreadActions("rt"))

    // Awaited without `act`, which would also flush a re-read that `removeTurn` did not wait for
    expect(await actions.current.removeTurn("t2", { restoreFiles: false })).toEqual(["t2", "t3"])
    expect(itemIds()).toEqual(["a1"])
  })

  it("has a thread left before the removal answered read again when it comes back", async () => {
    addThread("rr", { items: [assistant("a1", "t1"), assistant("a2", "t2")] })
    const view = mountThread("rr")
    await vi.waitFor(() => expect(view.current.items).toHaveLength(2))
    const { result: actions } = renderHook(() => useThreadActions("rr"))
    unmounts.pop()!()

    await actions.current.removeTurn("t2", { restoreFiles: false })

    const back = mountThread("rr")
    await vi.waitFor(() => expect(back.current.items.map(({ itemId }) => itemId)).toEqual(["a1"]))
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
