// An imported thread's old history (`GET /{id}/history`, contract imported-threads) leads its live transcript.
// @vitest-environment node
import { act } from "@testing-library/react"
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest"
import type { EngineEvent, ImportedFrom, ThreadItem, ThreadSummary, TranscriptItem } from "@/lib/domain/threads"
import { liveThread } from "../liveThread"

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
    if (type === "subscribe") this.emit({ type: "subscribed", threadId, resumed: cursor !== undefined })
  }

  close() {}

  open() {
    this.readyState = FakeSocket.OPEN
    act(() => this.onopen?.())
  }

  emit(frame: object) {
    act(() => this.onmessage?.({ data: JSON.stringify(frame) }))
  }
}

const at = "2026-01-01T00:00:00Z"
const IMPORTED: ImportedFrom = { source: "pi", path: "/home/u/.pi/agent/sessions/s.jsonl", continuable: true }

const HISTORY: ThreadItem[] = [
  { kind: "user", itemId: "history:u1", text: "old question", contextLabels: [], images: [{ url: "/api/threads/legacy/s/images/u1/0", mimeType: "image/png" }] },
  { kind: "toolCall", itemId: "history:t1", callId: "k1", toolName: "bash", args: { command: "ls" }, result: { content: "a.txt", isError: false, images: [] } },
  { kind: "harness", itemId: "history:c1", harness: "pi", type: "custom/factory-state", payload: { content: "x" } },
]

function assistant(id: string): TranscriptItem {
  return { id, turn: "turn-1", at, type: "assistant", text: id }
}

function added(threadId: string, id: string): object {
  const event: EngineEvent = { type: "item.added", item: assistant(id), cursor: `c-${id}`, session: threadId, at }
  return { type: "event", threadId, event }
}

function summary(threadId: string): ThreadSummary {
  return {
    threadId, title: null, cwd: "/repo", harness: "pi", model: { harness: "pi", model: "m", thinking: null }, role: null,
    createdAt: at, updatedAt: at, status: "idle", archived: false, pinned: false, isReadOnly: false, parentThreadId: null,
    imported: threadId.startsWith("imported") ? IMPORTED : null,
  }
}

const NEWER_HISTORY: ThreadItem[] = [
  ...HISTORY,
  { kind: "user", itemId: "history:u2", text: "terminal question", contextLabels: [], images: [] },
]

const historyReads: string[] = []
/** The `/history` answers still to give, oldest first; once spent, every read answers `HISTORY`. */
const historyAnswers: (() => Response)[] = []

function jsonResponse(body: unknown): Response {
  return new Response(JSON.stringify(body), { status: 200, headers: { "Content-Type": "application/json" } })
}

async function fakeFetch(input: RequestInfo | URL): Promise<Response> {
  const path = new URL(String(input)).pathname
  const [, threadId, rest] = path.match(/\/threads\/([^/]+)(\/items|\/history|\/checkpoints|\/pending|\/tool-status)?$/) ?? []
  if (!threadId) throw new Error(`Unexpected request ${path}`)
  if (rest === "/checkpoints") return jsonResponse([])
  if (rest === "/pending") return jsonResponse([])
  if (rest === "/tool-status") return jsonResponse({ lines: [] })
  if (rest === "/items") return jsonResponse({ items: [assistant(`${threadId}-live0`)] })
  if (rest === "/history") {
    historyReads.push(threadId)
    return historyAnswers.shift()?.() ?? jsonResponse({ items: HISTORY, complete: true })
  }
  return jsonResponse(summary(threadId))
}

function openSocket(): FakeSocket {
  const socket = FakeSocket.instances.at(-1)!
  if (socket.readyState !== FakeSocket.OPEN) socket.open()
  return socket
}

function items(threadId: string): ThreadItem[] {
  const { transcript } = liveThread(threadId).store.get().thread
  return [...transcript.items, ...(transcript.streaming ? [transcript.streaming] : [])]
}

function itemIds(threadId: string): string[] {
  return items(threadId).map((item) => item.itemId)
}

const releases: (() => void)[] = []

beforeAll(() => {
  vi.stubGlobal("WebSocket", FakeSocket)
  // The platform's online and focus signals listen on both, the only DOM a live thread needs
  vi.stubGlobal("window", new EventTarget())
  vi.stubGlobal("document", new EventTarget())
  vi.stubGlobal("fetch", vi.fn(fakeFetch))
})

afterEach(() => {
  releases.splice(0).forEach((release) => release())
  historyReads.length = 0
  historyAnswers.length = 0
})

describe("an imported thread's history", () => {
  it("leads the live items, also after live events and a resync, and is read once", async () => {
    releases.push(liveThread("imported-1").attach())
    const socket = openSocket()
    await vi.waitFor(() => expect(itemIds("imported-1")).toEqual(["history:u1", "history:t1", "history:c1", "imported-1-live0"]))

    socket.emit(added("imported-1", "live1"))
    await vi.waitFor(() => expect(itemIds("imported-1")).toEqual(["history:u1", "history:t1", "history:c1", "imported-1-live0", "live1"]))

    socket.emit({ type: "resync", threadId: "imported-1" })
    await vi.waitFor(() => expect(liveThread("imported-1").store.get().isLoaded).toBe(true))
    expect(itemIds("imported-1")).toEqual(["history:u1", "history:t1", "history:c1", "imported-1-live0"])
    expect(historyReads).toEqual(["imported-1"])
  })

  it("answers history image URLs on the API base, not as bare /api paths", async () => {
    releases.push(liveThread("imported-2").attach())
    openSocket()
    await vi.waitFor(() => expect(itemIds("imported-2")).toContain("history:u1"))
    const [user] = items("imported-2")
    expect(user.kind === "user" && user.images[0].url).toMatch(/^https?:\/\/.+\/threads\/legacy\/s\/images\/u1\/0$/)
  })

  it("is replaced by a re-read after threads_changed, and kept when the re-read fails", async () => {
    releases.push(liveThread("imported-3").attach())
    const socket = openSocket()
    await vi.waitFor(() => expect(itemIds("imported-3")).toEqual(["history:u1", "history:t1", "history:c1", "imported-3-live0"]))

    historyAnswers.push(() => jsonResponse({ items: NEWER_HISTORY, complete: true }))
    socket.emit({ type: "threads_changed", threadIds: ["imported-3"] })
    const withTerminalTurn = ["history:u1", "history:t1", "history:c1", "history:u2", "imported-3-live0"]
    await vi.waitFor(() => expect(itemIds("imported-3")).toEqual(withTerminalTurn))

    historyAnswers.push(() => new Response("down", { status: 500 }))
    socket.emit({ type: "threads_changed", threadIds: ["imported-3"] })
    await vi.waitFor(() => expect(historyReads).toHaveLength(3))
    await vi.waitFor(() => expect(liveThread("imported-3").store.get().error).not.toBeNull())
    expect(itemIds("imported-3")).toEqual(withTerminalTurn)
  })

  it("never reads history for a thread that is not imported", async () => {
    releases.push(liveThread("plain").attach())
    openSocket()
    await vi.waitFor(() => expect(itemIds("plain")).toEqual(["plain-live0"]))
    expect(historyReads).toEqual([])
  })
})
