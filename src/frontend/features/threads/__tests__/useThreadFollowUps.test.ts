// Held follow-ups against a fake backend: sent as `prompt` one per ended turn in order, never while the thread runs,
// and `takeBack` hands back the unsent ones so none goes out afterwards.
import { act, renderHook } from "@testing-library/react"
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest"
import type { EngineEvent, ThreadSummary } from "@/lib/domain/threads"
import { useThreadFollowUps } from "../useThreadFollowUps"

/** An engine event without the fields the fake socket fills in. */
type EventBody = EngineEvent extends infer Event ? (Event extends unknown ? Omit<Event, "cursor" | "session" | "at"> : never) : never

const at = "2026-01-01T00:00:00Z"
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

function runningSummary(threadId: string): ThreadSummary {
  return {
    threadId, title: null, cwd: "/w", harness: "pi", model: { harness: "pi", model: "m", thinking: null }, role: null,
    createdAt: at, updatedAt: at, status: "running", archived: false, pinned: false, parentThreadId: null, imported: null,
  }
}

/** The bodies posted to `/send`, per thread. */
const sent: { threadId: string; text: string; mode: string }[] = []

function jsonResponse(body: unknown): Response {
  return new Response(JSON.stringify(body), { status: 200, headers: { "Content-Type": "application/json" } })
}

async function fakeFetch(input: RequestInfo | URL, init?: RequestInit): Promise<Response> {
  const path = new URL(String(input)).pathname
  const [, threadId, rest = ""] = path.match(/\/threads\/([^/]+)(\/[a-z-]+)?$/) ?? []
  switch (rest) {
    case "":
      return jsonResponse(runningSummary(threadId))
    case "/items":
      return jsonResponse({ items: [] })
    case "/checkpoints":
      return jsonResponse([])
    case "/ui-parts":
      return jsonResponse({ parts: [] })
    case "/pending":
      return jsonResponse([])
    case "/tool-status":
      return jsonResponse({ lines: [] })
    case "/send": {
      const { text, mode } = JSON.parse(String(init?.body))
      sent.push({ threadId, text, mode })
      return new Response(null, { status: 204 })
    }
  }
  throw new Error(`Unexpected request ${path}`)
}

function socket(): FakeSocket {
  const current = FakeSocket.instances.at(-1)!
  if (current.readyState !== FakeSocket.OPEN) current.open()
  return current
}

function endTurn(threadId: string, turn: string) {
  socket().emit(threadId, { type: "turn.ended", turn, result: { status: "completed", usage: null } })
}

function startTurn(threadId: string, turn: string) {
  socket().emit(threadId, { type: "turn.started", turn })
}

/** Let the fake fetches and the store updates they cause settle. */
async function settle() {
  await act(() => new Promise((resolve) => setTimeout(resolve, 20)))
}

function textsSentTo(threadId: string): string[] {
  return sent.filter((body) => body.threadId === threadId).map((body) => body.text)
}

const unmounts: (() => void)[] = []

function mountFollowUps(threadId: string) {
  const { result, unmount } = renderHook(() => useThreadFollowUps(threadId))
  unmounts.push(unmount)
  return result
}

beforeAll(() => {
  vi.stubGlobal("WebSocket", FakeSocket)
  vi.stubGlobal("fetch", vi.fn(fakeFetch))
})

afterEach(() => {
  unmounts.splice(0).forEach((unmount) => unmount())
  sent.length = 0
})

describe("useThreadFollowUps", () => {
  it("sends nothing while the thread runs, then one held text per ended turn, in order, as prompt", async () => {
    const followUps = mountFollowUps("order")
    act(() => {
      followUps.current.hold("first", [])
      followUps.current.hold("second", [])
    })
    socket()
    await settle()
    expect(sent).toEqual([])
    expect(followUps.current.texts).toEqual(["first", "second"])

    endTurn("order", "t1")
    await settle()
    expect(sent).toEqual([{ threadId: "order", text: "first", mode: "prompt" }])
    expect(followUps.current.texts).toEqual(["second"])

    startTurn("order", "t2")
    await settle()
    expect(textsSentTo("order")).toEqual(["first"])

    endTurn("order", "t2")
    await settle()
    expect(textsSentTo("order")).toEqual(["first", "second"])
    expect(followUps.current.texts).toEqual([])
  })

  it("sends a follow-up held after the thread was let go and held again, once its turn ends", async () => {
    const firstView = mountFollowUps("again")
    act(() => firstView.current.hold("A", []))
    socket()
    await settle()
    endTurn("again", "t1")
    await settle()
    expect(textsSentTo("again")).toEqual(["A"])
    unmounts.splice(0).forEach((unmount) => unmount())

    const secondView = mountFollowUps("again")
    act(() => secondView.current.hold("C", []))
    await settle()
    expect(textsSentTo("again")).toEqual(["A"])
    endTurn("again", "t2")
    await settle()
    expect(textsSentTo("again")).toEqual(["A", "C"])
  })

  it("hands back the unsent texts on takeBack and sends none of them afterwards", async () => {
    const followUps = mountFollowUps("back")
    act(() => {
      followUps.current.hold("one", [])
      followUps.current.hold("two", [])
    })
    socket()
    await settle()

    let takenBack: string[] = []
    act(() => {
      takenBack = followUps.current.takeBack()
    })
    expect(takenBack).toEqual(["one", "two"])
    expect(followUps.current.texts).toEqual([])

    endTurn("back", "t1")
    await settle()
    expect(textsSentTo("back")).toEqual([])
  })
})
