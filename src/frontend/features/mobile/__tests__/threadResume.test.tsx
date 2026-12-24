// The phone's thread view across a dropped socket (thread routes faked at fetch, the thread socket faked as lib/client's
// stream tests do): it shows the thread reconnecting, and after the reopen every event once, none lost, none doubled,
// though the backend re-delivers the last event seen before the drop.
import { act, render, screen, waitFor } from "@testing-library/react"
import { beforeAll, describe, expect, it, vi } from "vitest"
import type { EngineEvent, ThreadSummary, TranscriptItem } from "@/lib/domain/threads"
import { ThreadConversation } from "../thread/ThreadConversation"

const THREAD_ID = "resuming"
const RECONNECT_WAIT_MS = 5_000
const at = "2026-01-01T00:00:00Z"

class FakeSocket {
  static OPEN = 1
  static instances: FakeSocket[] = []
  readyState = 0
  subscribes: { cursor?: string }[] = []
  onopen: (() => void) | null = null
  onmessage: ((message: { data: string }) => void) | null = null
  onclose: ((event: { reason: string }) => void) | null = null

  constructor() {
    FakeSocket.instances.push(this)
  }

  send(data: string) {
    const frame = JSON.parse(data) as { type: string; cursor?: string }
    if (frame.type === "subscribe") this.subscribes.push({ cursor: frame.cursor })
  }

  close() {}

  open() {
    this.readyState = FakeSocket.OPEN
    act(() => this.onopen?.())
  }

  deliver(events: EngineEvent[]) {
    act(() => events.forEach((event) => this.onmessage?.({ data: JSON.stringify({ type: "event", threadId: THREAD_ID, event }) })))
  }

  /** The connection breaks under the client. */
  drop() {
    this.readyState = 3
    act(() => this.onclose?.({ reason: "" }))
  }
}

/** Every event the engine emitted for the thread, in order: what a subscribe with a cursor is answered from. */
const engineLog: EngineEvent[] = []

function engineEvent(body: { type: "turn.started"; turn: string } | { type: "item.added"; item: TranscriptItem }): EngineEvent {
  return { ...body, cursor: `c${engineLog.length + 1}`, session: THREAD_ID, at }
}

function toolCall(name: string): TranscriptItem {
  return { id: name, turn: "t2", at, type: "tool_call", callId: name, name, input: {} }
}

function summary(): ThreadSummary {
  return {
    threadId: THREAD_ID, title: null, cwd: "/w", harness: "pi", model: { harness: "pi", model: "m", thinking: null }, role: null,
    createdAt: at, updatedAt: at, status: "idle", archived: false, pinned: false, isReadOnly: false, parentThreadId: null, imported: null,
  }
}

function jsonResponse(body: unknown): Response {
  return new Response(JSON.stringify(body), { status: 200, headers: { "Content-Type": "application/json" } })
}

async function fakeFetch(input: RequestInfo | URL, init?: RequestInit): Promise<Response> {
  const request = input instanceof Request ? input : new Request(String(input), init)
  const path = new URL(request.url).pathname
  if (path.endsWith("/threads/harnesses")) return jsonResponse([])
  const route = path.match(/\/threads\/[^/]+(\/[a-z-]+)?$/)?.[1] ?? ""
  switch (route) {
    case "": return jsonResponse(summary())
    case "/items": return jsonResponse({ items: [{ id: "u1", turn: "t1", at, type: "user", content: [{ type: "text", text: "Start" }] }] })
    case "/checkpoints": return jsonResponse([])
    case "/ui-parts": return jsonResponse({ parts: [] })
    case "/pending": return jsonResponse([])
    case "/tool-status": return jsonResponse({ lines: [] })
    case "/secrets": return jsonResponse({ requests: [] })
  }
  throw new Error(`Unexpected request ${path}`)
}

/** The engine emits `events`; a live socket receives them at once. */
function emit(socket: FakeSocket | null, ...bodies: Parameters<typeof engineEvent>[0][]) {
  const events = bodies.map((body) => {
    const event = engineEvent(body)
    engineLog.push(event)
    return event
  })
  socket?.deliver(events)
}

/** The backend's answer to a resubscribe from `cursor`: the event at the cursor again (at-least-once), then every later one. */
function replayFrom(socket: FakeSocket, cursor: string) {
  const resumeIndex = engineLog.findIndex((event) => event.cursor === cursor)
  socket.deliver(engineLog.slice(resumeIndex))
}

beforeAll(() => {
  vi.stubGlobal("WebSocket", FakeSocket)
  vi.stubGlobal("fetch", vi.fn(fakeFetch))
})

describe("the phone's thread view after a dropped socket", () => {
  it("shows the thread reconnecting, then every event once after the reopen", async () => {
    render(<ThreadConversation threadId={THREAD_ID} />)
    const firstSocket = FakeSocket.instances[0]
    firstSocket.open()
    await screen.findByText("Start")
    emit(firstSocket, { type: "turn.started", turn: "t2" }, { type: "item.added", item: toolCall("event-1") }, { type: "item.added", item: toolCall("event-2") })
    await screen.findByText("event-2")

    firstSocket.drop()
    expect(await screen.findByRole("status", { name: "Thread connection" })).toHaveTextContent("Reconnecting")
    emit(null, { type: "item.added", item: toolCall("event-3") }, { type: "item.added", item: toolCall("event-4") })

    await waitFor(() => expect(FakeSocket.instances).toHaveLength(2), { timeout: RECONNECT_WAIT_MS })
    const secondSocket = FakeSocket.instances[1]
    secondSocket.open()
    await waitFor(() => expect(secondSocket.subscribes).toEqual([{ cursor: "c3" }]))
    replayFrom(secondSocket, "c3")

    await screen.findByText("event-4")
    for (const name of ["event-1", "event-2", "event-3", "event-4"]) expect(screen.getAllByText(name)).toHaveLength(1)
    await waitFor(() => expect(screen.queryByRole("status", { name: "Thread connection" })).toBeNull())
  }, RECONNECT_WAIT_MS * 2)
})
