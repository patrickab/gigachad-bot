// The thread actions against a fake backend: `removeTurn` re-reads the thread before it resolves, a dry run changes nothing.
import { act, renderHook } from "@testing-library/react"
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest"
import { liveThread } from "@/lib/client"
import type { TranscriptItem, TurnId } from "@/lib/domain/threads"
import { useThreadActions } from "../useThread"

const AT = "2026-01-01T00:00:00Z"
const THREAD_ID = "remove"
let items: TranscriptItem[] = []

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

  send() {}

  close() {}
}

function openSocket() {
  const socket = FakeSocket.instances.at(-1)!
  if (socket.readyState === FakeSocket.OPEN) return
  socket.readyState = FakeSocket.OPEN
  act(() => socket.onopen?.())
}

function jsonResponse(body: unknown): Response {
  return new Response(JSON.stringify(body), { headers: { "Content-Type": "application/json" } })
}

function summary() {
  return {
    threadId: THREAD_ID, title: null, cwd: "/w", harness: "pi-bare", model: { harness: "pi-bare", model: "m", thinking: null }, role: null,
    createdAt: AT, updatedAt: AT, status: "idle", archived: false, pinned: false, parentThreadId: null, imported: null,
  }
}

/** The turns of `items` from `turn` on, in order of first appearance. */
function turnsFrom(turn: TurnId): TurnId[] {
  const turns = [...new Set(items.map((item) => item.turn))]
  return turns.slice(turns.indexOf(turn))
}

async function fakeFetch(input: RequestInfo | URL, init?: RequestInit): Promise<Response> {
  const rest = new URL(String(input)).pathname.replace(/^.*\/threads\/[^/]+/, "")
  switch (rest) {
    case "": return jsonResponse(summary())
    case "/items": return jsonResponse({ items })
    case "/checkpoints": return jsonResponse([])
    case "/ui-parts": return jsonResponse({ parts: [] })
    case "/pending": return jsonResponse([])
    case "/tool-status": return jsonResponse({ lines: [] })
    case "/remove-turn": {
      const { turn, dryRun } = JSON.parse(String(init?.body)) as { turn: TurnId; dryRun: boolean }
      const droppedTurns = turnsFrom(turn)
      if (!dryRun) items = items.filter((item) => !droppedTurns.includes(item.turn))
      return jsonResponse({ droppedTurns })
    }
  }
  throw new Error(`Unexpected request ${rest}`)
}

function item(id: string, turn: TurnId): TranscriptItem {
  return { id, turn, at: AT, type: "assistant", text: id }
}

const releases: (() => void)[] = []

beforeAll(() => {
  vi.stubGlobal("WebSocket", FakeSocket)
  vi.stubGlobal("fetch", vi.fn(fakeFetch))
})

afterEach(() => releases.splice(0).forEach((release) => release()))

describe("removeTurn", () => {
  it("re-reads the thread before a non-dry run resolves; a dry run changes nothing", async () => {
    items = [item("a1", "turn-1"), item("a2", "turn-2"), item("a3", "turn-3")]
    const live = liveThread(THREAD_ID)
    releases.push(live.attach())
    openSocket()
    await vi.waitFor(() => expect(live.store.get().isLoaded).toBe(true))
    const { result } = renderHook(() => useThreadActions(THREAD_ID))
    const itemIds = () => live.store.get().thread.transcript.items.map(({ itemId }) => itemId)

    expect(await result.current.removeTurn("turn-2", { dryRun: true })).toEqual(["turn-2", "turn-3"])
    expect(itemIds()).toEqual(["a1", "a2", "a3"])

    expect(await result.current.removeTurn("turn-2", { restoreFiles: false })).toEqual(["turn-2", "turn-3"])
    expect(itemIds()).toEqual(["a1"])
  })
})
