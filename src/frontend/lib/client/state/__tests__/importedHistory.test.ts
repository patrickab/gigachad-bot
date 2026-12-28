// An imported thread's old history leads its live transcript.
// @vitest-environment node
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest"
import {
  addThread, backend, type EventBody, installFakeThreadBackend, resetFakeThreadBackend, socket, threadReads,
} from "@/__tests__/threadBackend"
import { assistantItem, threadSummary } from "@/__tests__/threadFixtures"
import type { ImportedFrom, ThreadItem } from "@/lib/domain/threads"
import { liveThread } from "../liveThread"

const IMPORTED: ImportedFrom = { source: "pi", path: "/home/u/.pi/agent/sessions/s.jsonl", continuable: true }

const HISTORY: ThreadItem[] = [
  { kind: "user", itemId: "history:u1", text: "old question", contextLabels: [], images: [{ url: "/api/threads/legacy/s/images/u1/0", mimeType: "image/png" }] },
  { kind: "toolCall", itemId: "history:t1", callId: "k1", toolName: "bash", args: { command: "ls" }, result: { content: "a.txt", isError: false, images: [] } },
  { kind: "harness", itemId: "history:c1", harness: "pi", type: "custom/factory-state", payload: { content: "x" } },
]

const assistant = (id: string) => assistantItem(id, "turn-1", id)
const added = (id: string): EventBody => ({ type: "item.added", item: assistant(id) })

const NEWER_HISTORY: ThreadItem[] = [
  ...HISTORY,
  { kind: "user", itemId: "history:u2", text: "terminal question", contextLabels: [], images: [] },
]

/** The `/history` answers still to give, oldest first; once spent, every read answers `HISTORY`. */
const historyAnswers: (() => Response)[] = []

function historyResponse(items: ThreadItem[]): Response {
  return Response.json({ items, complete: true })
}

/** A thread with one live item; its history is read only if it is `imported`. */
function addLiveThread(threadId: string, imported: ImportedFrom | null = IMPORTED) {
  addThread(threadId, { summary: threadSummary(threadId, { imported }), items: [assistant(`${threadId}-live0`)] })
}

function items(threadId: string): ThreadItem[] {
  const { transcript } = liveThread(threadId).store.get().thread
  return [...transcript.items, ...(transcript.streaming ? [transcript.streaming] : [])]
}

function itemIds(threadId: string): string[] {
  return items(threadId).map((item) => item.itemId)
}

const releases: (() => void)[] = []

beforeAll(() => installFakeThreadBackend())

beforeEach(() => {
  backend.answers.set("GET /history", () => historyAnswers.shift()?.() ?? historyResponse(HISTORY))
})

afterEach(() => {
  releases.splice(0).forEach((release) => release())
  resetFakeThreadBackend()
  historyAnswers.length = 0
})

describe("an imported thread's history", () => {
  it("leads the live items, also after live events and a resync, and is read once", async () => {
    addLiveThread("imported-1")
    releases.push(liveThread("imported-1").attach())
    socket()
    await vi.waitFor(() => expect(itemIds("imported-1")).toEqual(["history:u1", "history:t1", "history:c1", "imported-1-live0"]))

    socket().emit("imported-1", added("live1"))
    await vi.waitFor(() => expect(itemIds("imported-1")).toEqual(["history:u1", "history:t1", "history:c1", "imported-1-live0", "live1"]))

    socket().frame({ type: "resync", threadId: "imported-1" })
    await vi.waitFor(() => expect(liveThread("imported-1").store.get().isLoaded).toBe(true))
    expect(itemIds("imported-1")).toEqual(["history:u1", "history:t1", "history:c1", "imported-1-live0"])
    expect(threadReads("/history")).toEqual(["imported-1"])
  })

  it("answers history image URLs on the API base, not as bare /api paths", async () => {
    addLiveThread("imported-2")
    releases.push(liveThread("imported-2").attach())
    socket()
    await vi.waitFor(() => expect(itemIds("imported-2")).toContain("history:u1"))
    const [user] = items("imported-2")
    expect(user.kind === "user" && user.images[0].url).toMatch(/^https?:\/\/.+\/threads\/legacy\/s\/images\/u1\/0$/)
  })

  it("is replaced by a re-read after threads_changed, and kept when the re-read fails", async () => {
    addLiveThread("imported-3")
    releases.push(liveThread("imported-3").attach())
    socket()
    await vi.waitFor(() => expect(itemIds("imported-3")).toEqual(["history:u1", "history:t1", "history:c1", "imported-3-live0"]))

    historyAnswers.push(() => historyResponse(NEWER_HISTORY))
    socket().frame({ type: "threads_changed", threadIds: ["imported-3"] })
    const withTerminalTurn = ["history:u1", "history:t1", "history:c1", "history:u2", "imported-3-live0"]
    await vi.waitFor(() => expect(itemIds("imported-3")).toEqual(withTerminalTurn))

    historyAnswers.push(() => new Response("down", { status: 500 }))
    socket().frame({ type: "threads_changed", threadIds: ["imported-3"] })
    await vi.waitFor(() => expect(threadReads("/history")).toHaveLength(3))
    await vi.waitFor(() => expect(liveThread("imported-3").store.get().error).not.toBeNull())
    expect(itemIds("imported-3")).toEqual(withTerminalTurn)
  })

  it("never reads history for a thread that is not imported", async () => {
    addLiveThread("plain", null)
    releases.push(liveThread("plain").attach())
    socket()
    await vi.waitFor(() => expect(itemIds("plain")).toEqual(["plain-live0"]))
    expect(threadReads("/history")).toEqual([])
  })
})
