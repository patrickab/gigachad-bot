// A live thread's harness-neutral features against a fake backend: status lines, pending messages, live notices.
// @vitest-environment node
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest"
import { addThread, installFakeThreadBackend, resetFakeThreadBackend, socket } from "@/__tests__/threadBackend"
import type { PendingMessage, TranscriptItem } from "@/lib/domain/threads"
import { liveThread, NOTICE_DURATION_MS } from "../liveThread"

const EARLIER = "2026-01-01T00:00:01Z"
const LATER = "2026-01-01T00:00:02Z"
const LATEST = "2026-01-01T00:00:03Z"
const HARNESS = { kind: "harness" } as const
const QUEUED: PendingMessage = { id: "m1", delivery: "queue", text: "after this", at: EARLIER }

const releases: (() => void)[] = []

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

beforeAll(() => installFakeThreadBackend())

afterEach(() => {
  releases.splice(0).forEach((release) => release())
  resetFakeThreadBackend()
  vi.useRealTimers()
})

describe("status lines", () => {
  it("merge engine items and tool-server lines: null clears, the later at wins", async () => {
    const thread = addThread("status", {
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

    thread.toolStatus = [{ server: "gigachad", key: "build", text: "green", at: LATER }]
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
