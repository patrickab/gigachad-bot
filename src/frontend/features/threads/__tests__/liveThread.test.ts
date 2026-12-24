// A thread's checkpoints against a fake backend: a rewind re-reads items and checkpoints, `turn.ended` re-reads checkpoints,
// `removeTurn` re-reads the thread before it resolves and changes nothing in a dry run.
import { act, renderHook } from "@testing-library/react"
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest"
import type { Checkpoint, EngineEvent, ThreadSummary, TranscriptItem, TurnId } from "@/lib/domain/threads"
import { errorLine, liveThread } from "@/lib/client"
import { useThread, useThreadActions } from "../useThread"

/** An engine event without the fields the fake socket fills in. */
type EventBody = EngineEvent extends infer Event ? (Event extends unknown ? Omit<Event, "cursor" | "session" | "at"> : never) : never

let cursor = 0

/** The backend's end of the page's socket. */
class FakeSocket {
  static OPEN = 1
  static instances: FakeSocket[] = []
  readyState = 0
  onopen: (() => void) | null = null
  onmessage: ((message: { data: string }) => void) | null = null
  onclose: ((event: { reason: string }) => void) | null = null

  constructor() {
    FakeSocket.instances.push(this)
  }

  send() {}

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

/** The backend's persisted thread state, and the routes it was asked for. */
const persisted = new Map<string, { items: TranscriptItem[]; checkpoints: Checkpoint[] }>()
const requests: string[] = []

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(body === null ? null : JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } })
}

/** Keep the transcript up to the checkpoint's turn, as the engine's rewind does. */
function rewind(threadId: string, checkpointId: string) {
  const thread = persisted.get(threadId)!
  const kept = thread.checkpoints.findIndex((candidate) => candidate.id === checkpointId)
  const keptTurns = new Set(thread.checkpoints.slice(0, kept + 1).map((candidate) => candidate.turn))
  thread.items = thread.items.filter((item) => keptTurns.has(item.turn))
  thread.checkpoints = thread.checkpoints.slice(0, kept + 1)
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
  requests.push(`${init?.method ?? "GET"} ${rest || "/"}`)
  switch (rest) {
    case "":
      return jsonResponse(summary(threadId))
    case "/items":
      return jsonResponse({ items: thread.items })
    case "/checkpoints":
      return jsonResponse(thread.checkpoints)
    case "/pending":
      return jsonResponse([])
    case "/tool-status":
      return jsonResponse({ lines: [] })
    case "/rewind":
      rewind(threadId, JSON.parse(String(init?.body)).checkpointId)
      return new Response(null, { status: 204 })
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
  persisted.clear()
  requests.length = 0
})

describe("a live thread's checkpoints", () => {
  it("re-reads items and checkpoints after a rewind, so the dropped turns leave the transcript", async () => {
    persisted.set("rw", {
      items: [user("u1", "t1"), assistant("a1", "t1"), user("u2", "t2"), assistant("a2", "t2")],
      checkpoints: [checkpoint("t1"), checkpoint("t2")],
    })
    const view = mountThread("rw")
    await vi.waitFor(() => expect(checkpointIdsOf(view)).toEqual([
      ["u1", "cp-t1"], ["a1", "cp-t1"], ["u2", "cp-t2"], ["a2", "cp-t2"],
    ]))
    requests.length = 0

    await act(() => view.current.actions.rewind("cp-t1", false))

    expect(checkpointIdsOf(view)).toEqual([["u1", "cp-t1"], ["a1", "cp-t1"]])
    expect(requests).toEqual(expect.arrayContaining(["POST /rewind", "GET /items", "GET /checkpoints"]))
  })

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
