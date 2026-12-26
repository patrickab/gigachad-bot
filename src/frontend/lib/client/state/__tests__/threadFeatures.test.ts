// A live thread's harness-neutral features against a fake backend: status lines, pending messages, live notices.
// The `removeTurn` action is tested with its hook in `features/threads/__tests__/liveThread.test.ts`.
// @vitest-environment node
import { act } from "@testing-library/react"
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest"
import type { EngineEvent, PendingMessage, ThreadServerFrame, ToolStatusLine, TranscriptItem } from "@/lib/domain/threads"
import { liveThread, NOTICE_DURATION_MS } from "../liveThread"

const AT = "2026-01-01T00:00:00Z"
const EARLIER = "2026-01-01T00:00:01Z"
const LATER = "2026-01-01T00:00:02Z"
const LATEST = "2026-01-01T00:00:03Z"
const HARNESS = { kind: "harness" } as const
const QUEUED: PendingMessage = { id: "m1", delivery: "queue", text: "after this", at: EARLIER }

interface FakeThread {
  items: TranscriptItem[]
  /** null: the harness has neither steer nor queue (409). */
  pending: PendingMessage[] | null
  toolStatus: ToolStatusLine[]
}

const threads = new Map<string, FakeThread>()
let cursor = 0

/** The backend's end of the page's socket: the real `threadSocket` talks to it. */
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

  send(data: string) {
    const { type, threadId, cursor } = JSON.parse(data)
    if (type === "subscribe") this.frame({ type: "subscribed", threadId, resumed: cursor !== undefined })
  }

  close() {}

  frame(frame: ThreadServerFrame) {
    act(() => this.onmessage?.({ data: JSON.stringify(frame) }))
  }

  emit(threadId: string, event: { type: "item.added" | "item.updated"; item: TranscriptItem } | { type: "pending.updated"; pending: PendingMessage[] }) {
    cursor += 1
    this.frame({ type: "event", threadId, event: { ...event, cursor: `c${cursor}`, session: threadId, at: AT } as EngineEvent })
  }
}

function socket(): FakeSocket {
  const current = FakeSocket.instances.at(-1)!
  if (current.readyState !== FakeSocket.OPEN) {
    current.readyState = FakeSocket.OPEN
    act(() => current.onopen?.())
  }
  return current
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } })
}

function summary(threadId: string) {
  return {
    threadId, title: null, cwd: "/w", harness: "pi-bare", model: { harness: "pi-bare", model: "m", thinking: null }, role: null,
    createdAt: AT, updatedAt: AT, status: "idle", archived: false, pinned: false, parentThreadId: null, imported: null,
  }
}

async function fakeFetch(input: RequestInfo | URL): Promise<Response> {
  const path = new URL(String(input)).pathname
  const [, threadId, rest = ""] = path.match(/\/threads\/([^/]+)(\/[a-z-]+)?$/) ?? []
  const thread = threads.get(threadId)
  if (!thread) throw new Error(`Unexpected request ${path}`)
  switch (rest) {
    case "": return jsonResponse(summary(threadId))
    case "/items": return jsonResponse({ items: thread.items })
    case "/checkpoints": return jsonResponse([])
    case "/ui-parts": return jsonResponse({ parts: [] })
    case "/pending": return thread.pending === null ? jsonResponse({ detail: "unsupported" }, 409) : jsonResponse(thread.pending)
    case "/tool-status": return jsonResponse({ lines: thread.toolStatus })
  }
  throw new Error(`Unexpected request ${path}`)
}

const releases: (() => void)[] = []

function addThread(threadId: string, fields: Partial<FakeThread> = {}) {
  threads.set(threadId, { items: [], pending: [], toolStatus: [], ...fields })
}

async function load(threadId: string) {
  const live = liveThread(threadId)
  releases.push(live.attach())
  socket()
  await vi.waitFor(() => expect(live.store.get().isLoaded).toBe(true))
  return live
}

function statusItem(id: string, key: string, text: string | null, at: string): TranscriptItem {
  return { id, turn: "turn-1", at, type: "status", origin: HARNESS, key, text }
}

function noticeItem(id: string, text: string): TranscriptItem {
  return { id, turn: "turn-1", at: EARLIER, type: "notice", origin: HARNESS, level: "info", text }
}

beforeAll(() => {
  vi.stubGlobal("WebSocket", FakeSocket)
  // The platform's online and focus signals listen on both, the only DOM a live thread needs
  vi.stubGlobal("window", new EventTarget())
  vi.stubGlobal("document", new EventTarget())
  vi.stubGlobal("fetch", vi.fn(fakeFetch))
})

afterEach(() => {
  releases.splice(0).forEach((release) => release())
  threads.clear()
  vi.useRealTimers()
})

describe("status lines", () => {
  it("merge engine items and tool-server lines: null clears, the later at wins", async () => {
    addThread("status", {
      items: [
        statusItem("s1", "agent-proc", "1 running", EARLIER),
        statusItem("s2", "lint", "dirty", EARLIER),
        statusItem("s3", "lint", null, LATER),
      ],
      toolStatus: [{ server: "gigachad", key: "agent-proc", text: "2 running", at: LATER }],
    })
    const live = await load("status")
    await vi.waitFor(() => expect(live.store.get().thread.statusLines).toEqual({ "agent-proc": "2 running" }))

    socket().emit("status", { type: "item.added", item: statusItem("s4", "agent-proc", null, LATEST) })
    await vi.waitFor(() => expect(live.store.get().thread.statusLines).toEqual({}))

    threads.get("status")!.toolStatus = [{ server: "gigachad", key: "build", text: "green", at: LATER }]
    socket().frame({ type: "tool_status_changed", threadId: "status" })
    await vi.waitFor(() => expect(live.store.get().thread.statusLines).toEqual({ build: "green" }))
  })
})

describe("pending messages", () => {
  it("follow the read and every pending.updated", async () => {
    addThread("pending", { pending: [QUEUED] })
    const live = await load("pending")
    expect(live.store.get().thread.pending).toEqual([QUEUED])

    socket().emit("pending", { type: "pending.updated", pending: [] })
    await vi.waitFor(() => expect(live.store.get().thread.pending).toEqual([]))
  })

  it("are none when the harness answers 409", async () => {
    addThread("no-pending", { pending: null })
    const live = await load("no-pending")
    expect(live.store.get().thread.pending).toEqual([])
    expect(live.store.get().error).toBeNull()
  })
})

describe("live notices", () => {
  it("come only from live notice items and tool_notice frames, and leave after their time", async () => {
    addThread("notices", { items: [noticeItem("n0", "from the read")] })
    const live = await load("notices")
    expect(live.store.get().notices).toEqual([])
    vi.useFakeTimers()

    socket().emit("notices", { type: "item.added", item: noticeItem("n1", "compacted") })
    socket().emit("notices", { type: "item.updated", item: noticeItem("n2", "updated, not new") })
    socket().frame({
      type: "tool_notice", threadId: "notices",
      notice: { id: "t1", level: "warning", text: "disk low", action: { label: "Open", kind: "url", url: "https://x" }, at: LATER },
    })
    await vi.advanceTimersByTimeAsync(100)
    expect(live.store.get().notices).toEqual([
      { id: "n1", level: "info", text: "compacted" },
      { id: "t1", level: "warning", text: "disk low", action: { label: "Open", kind: "url", url: "https://x" } },
    ])

    await vi.advanceTimersByTimeAsync(NOTICE_DURATION_MS)
    expect(live.store.get().notices).toEqual([])
  })
})
