// A fake of the backend's agent-thread routes and the page's thread socket, for views that hold live threads (Pi tab tests).
// Install it with `vi.stubGlobal` through `installFakeThreadBackend`; every test resets it with `resetFakeThreadBackend`.
import { act } from "@testing-library/react"
import { vi } from "vitest"
import type { EngineEvent, Harness, ThreadSummary, ThreadUsage, TranscriptItem } from "@/lib/domain/threads"

/** An engine event without the fields the fake socket fills in. */
export type EventBody = EngineEvent extends infer Event ? (Event extends unknown ? Omit<Event, "cursor" | "session" | "at"> : never) : never

const AT = "2026-01-01T00:00:00Z"
let cursor = 0

/** The backend's end of the page's socket. */
export class FakeSocket {
  static OPEN = 1
  static instances: FakeSocket[] = []
  readyState = 0
  onopen: (() => void) | null = null
  onmessage: ((message: { data: string }) => void) | null = null
  onclose: ((event: { reason: string }) => void) | null = null

  constructor(readonly url: string) {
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
    const frame = { type: "event", threadId, event: { ...event, cursor: `c${cursor}`, session: threadId, at: AT } }
    act(() => this.onmessage?.({ data: JSON.stringify(frame) }))
  }
}

export interface FakeThread {
  summary: ThreadSummary
  items: TranscriptItem[]
  usage?: ThreadUsage
}

export interface FakeRequest {
  method: string
  path: string
  body: unknown
}

export const backend = {
  harnesses: [] as Harness[],
  /** Set: `GET /threads/harnesses` fails with 503 and this detail. */
  harnessesError: null as string | null,
  threads: new Map<string, FakeThread>(),
  requests: [] as FakeRequest[],
  /** Answers `POST /threads`; by default registers and answers thread `t-new` on the posted cwd and model. */
  create: null as ((body: { cwd: string; model: ThreadSummary["model"] }) => Promise<Response>) | null,
}

export function threadSummary(threadId: string, overrides: Partial<ThreadSummary> = {}): ThreadSummary {
  return {
    threadId, title: null, cwd: "/w/repo", harness: "pi-bare", model: { harness: "pi-bare", model: "anthropic/claude", thinking: "medium" }, role: null,
    createdAt: AT, updatedAt: AT, status: "idle", archived: false, pinned: false, parentThreadId: null, imported: null, ...overrides,
  }
}

export function userItem(id: string, turn: string, text: string): TranscriptItem {
  return { id, turn, at: AT, type: "user", content: [{ type: "text", text }] }
}

export function assistantItem(id: string, turn: string, text: string): TranscriptItem {
  return { id, turn, at: AT, type: "assistant", text }
}

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } })
}

const THREAD_SOCKET_PATH = "/threads/ws"

const NO_CONTENT = () => new Response(null, { status: 204 })

function createDefault({ cwd, model }: { cwd: string; model: ThreadSummary["model"] }): Promise<Response> {
  const summary = threadSummary("t-new", { cwd, model, harness: model.harness })
  backend.threads.set(summary.threadId, { summary, items: [] })
  return Promise.resolve(json(summary))
}

function threadRoute(thread: FakeThread, rest: string, method: string): Response {
  if (method === "POST") return NO_CONTENT()
  switch (rest) {
    case "": return json(thread.summary)
    case "/items": return json({ items: thread.items })
    case "/checkpoints": return json([])
    case "/ui-parts": return json({ parts: [] })
    case "/commands": return json([])
    case "/secrets": return json({ requests: [] })
    case "/usage": return thread.usage ? json(thread.usage) : json({ detail: "no usage" }, 404)
  }
  return json({ detail: `unknown route ${rest}` }, 404)
}

async function fakeFetch(input: RequestInfo | URL, init?: RequestInit): Promise<Response> {
  const path = new URL(String(input)).pathname.replace(/^.*\/api/, "")
  const method = init?.method ?? "GET"
  const body = typeof init?.body === "string" ? JSON.parse(init.body) : null
  backend.requests.push({ method, path, body })
  if (path === "/threads/harnesses") return backend.harnessesError ? json({ detail: backend.harnessesError }, 503) : json(backend.harnesses)
  if (path === "/threads/usage") return json([])
  if (path === "/threads" && method === "POST") return (backend.create ?? createDefault)(body)
  if (path === "/threads") return json([...backend.threads.values()].map((thread) => thread.summary))
  if (path === "/threads/importable") return json([])
  if (path === "/threads/import") return json(threadSummary(`imported-${(body as { sessionId: string }).sessionId}`))
  if (path.startsWith("/pi/files")) return json({ files: [] })
  const [, threadId, rest = ""] = path.match(/^\/threads\/([^/]+)(\/[a-z-]+)?$/) ?? []
  const thread = threadId ? backend.threads.get(decodeURIComponent(threadId)) : undefined
  return thread ? threadRoute(thread, rest, method) : json({ detail: `unknown ${path}` }, 404)
}

export function installFakeThreadBackend() {
  vi.stubGlobal("WebSocket", FakeSocket)
  vi.stubGlobal("fetch", vi.fn(fakeFetch))
}

export function resetFakeThreadBackend() {
  backend.threads.clear()
  backend.requests.length = 0
  backend.create = null
  backend.harnessesError = null
}

/** The page's thread socket, opened; other sockets of the page (factory change notices) are passed over. */
export function socket(): FakeSocket {
  const current = FakeSocket.instances.findLast((instance) => new URL(instance.url).pathname.endsWith(THREAD_SOCKET_PATH))!
  if (current.readyState !== FakeSocket.OPEN) current.open()
  return current
}

/** The bodies of the requests made to `method path`. */
export function bodiesOf(method: string, path: string): unknown[] {
  return backend.requests.filter((request) => request.method === method && request.path === path).map((request) => request.body)
}
