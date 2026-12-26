// The thread's open secret requests against a fake backend: read from the route, re-read on frames and cursorless
// subscribes, answered and declined with the contract's bodies.
import { act, renderHook } from "@testing-library/react"
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest"
import { dropRestingThreads } from "@/lib/client"
import type { OpenSecretRequest, ThreadSummary } from "@/lib/domain/threads"
import { useThreadSecrets } from "../useThreadSecrets"

/** The backend's end of the page's socket: the real `threadSocket` talks to it. */
class FakeSocket {
  static OPEN = 1
  static instances: FakeSocket[] = []
  readyState = 0
  sent: { type: string; threadId: string; cursor?: string }[] = []
  onopen: (() => void) | null = null
  onmessage: ((message: { data: string }) => void) | null = null
  onclose: ((event: { reason: string }) => void) | null = null

  constructor() {
    FakeSocket.instances.push(this)
  }

  send(data: string) {
    const frame = JSON.parse(data)
    this.sent.push(frame)
    if (frame.type === "subscribe") this.emit({ type: "subscribed", threadId: frame.threadId, resumed: frame.cursor !== undefined })
  }

  close() {}

  /** The connection breaks under the client. */
  drop() {
    act(() => this.onclose?.({ reason: "" }))
  }

  open() {
    this.readyState = FakeSocket.OPEN
    act(() => this.onopen?.())
  }

  emit(frame: object) {
    act(() => this.onmessage?.({ data: JSON.stringify(frame) }))
  }
}

const at = "2026-01-01T00:00:00Z"
const THREAD = "t1"

function summary(threadId: string): ThreadSummary {
  return {
    threadId, title: null, cwd: "/repo", harness: "pi", model: { harness: "pi", model: "m", thinking: null }, role: null,
    createdAt: at, updatedAt: at, status: "idle", archived: false, pinned: false, isReadOnly: false, parentThreadId: null, imported: null,
  }
}

function secretRequest(requestId: string): OpenSecretRequest {
  return { requestId, name: `NAME_${requestId}`, purpose: "deploy", createdAt: at }
}

/** The backend's open requests per thread, the secret reads and the posted answers. */
let openRequests: OpenSecretRequest[] = []
let secretReads = 0
const posted: { path: string; body: unknown }[] = []
let refusal: string | null = null

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } })
}

async function fakeFetch(input: RequestInfo | URL, init?: RequestInit): Promise<Response> {
  const path = new URL(String(input)).pathname
  if (init?.method === "POST") {
    posted.push({ path, body: JSON.parse(String(init.body)) })
    if (refusal) return jsonResponse({ detail: refusal }, 422)
    return new Response(null, { status: 204 })
  }
  if (path.endsWith("/secrets")) {
    secretReads += 1
    return jsonResponse({ requests: openRequests })
  }
  if (path.endsWith("/items")) return jsonResponse({ items: [] })
  if (path.endsWith("/checkpoints")) return jsonResponse([])
  if (path.endsWith("/pending")) return jsonResponse([])
  if (path.endsWith("/tool-status")) return jsonResponse({ lines: [] })
  return jsonResponse(summary(THREAD))
}

function currentSocket(): FakeSocket {
  return FakeSocket.instances.at(-1)!
}

beforeAll(() => {
  vi.stubGlobal("WebSocket", FakeSocket)
  vi.stubGlobal("fetch", vi.fn(fakeFetch))
})

beforeEach(() => dropRestingThreads())

afterEach(() => {
  openRequests = []
  secretReads = 0
  posted.length = 0
  refusal = null
})

describe("useThreadSecrets", () => {
  it("lists the open requests and re-reads them on its thread's frame and on a resubscribe without cursor", async () => {
    openRequests = [secretRequest("r1")]
    const { result, unmount } = renderHook(() => useThreadSecrets(THREAD))
    await vi.waitFor(() => expect(result.current.requests).toEqual([secretRequest("r1")]))
    const socket = currentSocket()
    if (socket.readyState !== FakeSocket.OPEN) socket.open()
    const readsAfterSubscribe = secretReads

    openRequests = [secretRequest("r1"), secretRequest("r2")]
    socket.emit({ type: "secrets_changed", threadId: "other" })
    socket.emit({ type: "secrets_changed", threadId: THREAD })
    await vi.waitFor(() => expect(result.current.requests).toHaveLength(2))
    expect(secretReads).toBe(readsAfterSubscribe + 1)

    openRequests = [secretRequest("r2")]
    socket.emit({ type: "resync", threadId: THREAD })
    expect(socket.sent.at(-1)).toEqual({ type: "subscribe", threadId: THREAD })
    await vi.waitFor(() => expect(result.current.requests).toEqual([secretRequest("r2")]))
    expect(secretReads).toBe(readsAfterSubscribe + 2)
    unmount()
  })

  it("shows a secret requested while the socket was down after the reconnect", async () => {
    const { result, unmount } = renderHook(() => useThreadSecrets(THREAD))
    const socket = currentSocket()
    if (socket.readyState !== FakeSocket.OPEN) socket.open()
    socket.emit({
      type: "event", threadId: THREAD,
      event: { type: "turn.started", turn: "turn-1", cursor: "c1", session: THREAD, at },
    })
    await vi.waitFor(() => expect(secretReads).toBe(2))

    socket.drop()
    openRequests = [secretRequest("r1")]
    act(() => { window.dispatchEvent(new Event("online")) })
    const reconnected = currentSocket()
    expect(reconnected).not.toBe(socket)
    reconnected.open()

    expect(reconnected.sent).toEqual([{ type: "subscribe", threadId: THREAD, cursor: "c1" }])
    await vi.waitFor(() => expect(result.current.requests).toEqual([secretRequest("r1")]))
    unmount()
  })

  it("answers with a reference and declines with the contract's bodies, and surfaces a refusal's message", async () => {
    openRequests = [secretRequest("r1")]
    const { result, unmount } = renderHook(() => useThreadSecrets(THREAD))
    await vi.waitFor(() => expect(result.current.requests).toHaveLength(1))

    await act(() => result.current.answer("r1", "bw://deploy/token"))
    await act(() => result.current.decline("r1"))
    expect(posted).toEqual([
      { path: `/api/threads/${THREAD}/secrets/r1`, body: { reference: "bw://deploy/token" } },
      { path: `/api/threads/${THREAD}/secrets/r1`, body: { decline: true } },
    ])

    refusal = "Vault is locked"
    await expect(result.current.answer("r1", "op://vault/item/field")).rejects.toThrow("Vault is locked")
    unmount()
  })
})
