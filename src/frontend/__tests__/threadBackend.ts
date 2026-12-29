// A fake of the backend's agent-thread routes and the page's thread socket, for tests that hold live threads, in jsdom and in
// the node environment. Install it with `installFakeThreadBackend` and reset it in every test with `resetFakeThreadBackend`.
import { act } from "@testing-library/react"
import { vi } from "vitest"
import { FakeSocket } from "@/__tests__/fakeSocket"
import { AT, threadSummary } from "@/__tests__/threadFixtures"
import { dropRestingThreads } from "@/lib/client"
import type {
  Checkpoint, ContextBreakdown, EngineEvent, Harness, OpenSecretRequest, PendingMessage, ThreadClientFrame, ThreadDefaults,
  ThreadServerFrame, ThreadSummary, ThreadUsage, ToolStatusLine, TranscriptItem, TurnId, UiPart,
} from "@/lib/domain/threads"

/** An engine event without the fields `engineEvent` fills in. */
export type EventBody = EngineEvent extends infer Event ? (Event extends unknown ? Omit<Event, "cursor" | "session" | "at"> : never) : never

type SubscribeFrame = Extract<ThreadClientFrame, { type: "subscribe" }>

let eventCount = 0

/** `event` as the engine sends it on `threadId`, with a cursor no other event has. */
export function engineEvent(threadId: string, event: EventBody): EngineEvent {
  eventCount += 1
  return { ...event, cursor: `c${eventCount}`, session: threadId, at: AT }
}

/** The backend's end of the page's thread socket. Whatever it does to the client runs in `act`. */
export class ThreadSocket extends FakeSocket {
  override send(data: string) {
    super.send(data)
    const frame: ThreadClientFrame = JSON.parse(data)
    if (frame.type === "subscribe" && !backend.areSubscriptionsHeld) this.confirm(frame.threadId)
  }

  override open() {
    act(() => super.open())
  }

  override drop(code?: number, reason?: string) {
    act(() => super.drop(code, reason))
  }

  /** The newest subscription of `threadId` stands; only needed while `backend.areSubscriptionsHeld`. */
  confirm(threadId: string) {
    const isResumed = this.subscriptionsOf(threadId).at(-1)?.cursor !== undefined
    this.frame({ type: "subscribed", threadId, resumed: isResumed })
  }

  /** The `subscribe` frames the client sent for `threadId`, in order. */
  subscriptionsOf(threadId: string): SubscribeFrame[] {
    const frames = this.frames as ThreadClientFrame[]
    return frames.filter((frame) => frame.type === "subscribe" && frame.threadId === threadId) as SubscribeFrame[]
  }

  /** Send one event on `threadId`; returns it, for its cursor. */
  emit(threadId: string, event: EventBody): EngineEvent {
    const sent = engineEvent(threadId, event)
    this.deliver([sent])
    return sent
  }

  /** Send several events at once, as they are: also one sent before. */
  deliver(events: EngineEvent[]) {
    act(() => events.forEach((event) => this.receive({ type: "event", threadId: event.session, event })))
  }

  /** Deliver a frame as the backend sends it, e.g. `tool_status_changed` or `tool_notice`. */
  frame(frame: ThreadServerFrame) {
    act(() => this.receive(frame))
  }
}

export interface FakeThread {
  summary: ThreadSummary
  items: TranscriptItem[]
  /** `GET /items` answers the newest this many items unless asked for more; absent: all. */
  pageSize?: number
  checkpoints?: Checkpoint[]
  /** null: the harness has neither steer nor queue (409). */
  pending?: PendingMessage[] | null
  toolStatus?: ToolStatusLine[]
  uiParts?: UiPart[]
  secrets?: OpenSecretRequest[]
  usage?: ThreadUsage
  /** `GET /context-breakdown`; absent: 409 (unsupported). */
  contextBreakdown?: ContextBreakdown
}

export interface FakeRequest {
  method: string
  path: string
  /** The query without its `?`. */
  query: string
  body: unknown
}

/** Answers a request in place of the kit, whose own answer it is given as it stood when the request came. */
type RouteAnswer = (kitAnswer: Response, request: FakeRequest) => Response | Promise<Response>

/** What the fake resolver gives a new thread in any cwd. */
export const THREAD_DEFAULTS: ThreadDefaults = { harness: "pi-bare", model: "anthropic/claude-haiku-4-5", thinking: "low", modelPlace: "role" }

export const PI_HARNESS: Harness = {
  id: "pi-bare", label: "Pi", capabilities: [], available: true,
  models: [{ id: "anthropic/claude", label: "Claude", contextWindow: 200000, thinkingLevels: ["off", "medium", "high"] }],
}

type NewThreadBody = { cwd: string; model?: ThreadSummary["model"] | null }

export const backend = {
  harnesses: [] as Harness[],
  /** Set: `GET /threads/harnesses` fails with 503 and this detail. */
  harnessesError: null as string | null,
  threads: new Map<string, FakeThread>(),
  requests: [] as FakeRequest[],
  /** Answers `POST /threads`; by default registers and answers thread `t-new` on the posted cwd and model (else `THREAD_DEFAULTS`). */
  create: null as ((body: NewThreadBody) => Promise<Response>) | null,
  /** The answers a test chooses, by method and route below any thread: `POST /send`, `POST /pending/p1/take-back`. */
  answers: new Map<string, RouteAnswer>(),
  /** Set: a subscription stands only once the test calls `confirm` on the socket. */
  areSubscriptionsHeld: false,
}

/** Give the backend a thread, empty and idle unless `fields` say otherwise; change the returned one to change later answers. */
export function addThread(threadId: string, fields: Partial<FakeThread> = {}): FakeThread {
  const thread = { summary: threadSummary(threadId), items: [], ...fields }
  backend.threads.set(threadId, thread)
  return thread
}

/** Hold back the answers of `route` (`GET /items`), each as it stood when its request came. Returns their release. */
export function holdAnswers(route: string): () => void {
  const { promise: released, resolve: release } = Promise.withResolvers<void>()
  backend.answers.set(route, async (kitAnswer) => {
    await released
    return kitAnswer
  })
  return release
}

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } })
}

const THREAD_SOCKET_PATH = "/threads/ws"

const NO_CONTENT = () => new Response(null, { status: 204 })

function createDefault({ cwd, model: picked }: NewThreadBody): Promise<Response> {
  const model = picked ?? THREAD_DEFAULTS
  const { summary } = addThread("t-new", { summary: threadSummary("t-new", { cwd, model, harness: model.harness }) })
  return Promise.resolve(json(summary))
}

const UNSUPPORTED = () => json({ detail: "unsupported" }, 409)

/** The turns of `items` from `turn` on, in order of first appearance. */
function turnsFrom(items: TranscriptItem[], turn: TurnId): TurnId[] {
  const turns = [...new Set(items.map((item) => item.turn))]
  const index = turns.indexOf(turn)
  return index < 0 ? [] : turns.slice(index)
}

function removeTurn(thread: FakeThread, body: { turn: TurnId }): Response {
  const droppedTurns = turnsFrom(thread.items, body.turn)
  if (droppedTurns.length === 0) return json({ detail: `unknown turn ${body.turn}` }, 404)
  thread.items = thread.items.filter((item) => !droppedTurns.includes(item.turn))
  return json({ droppedTurns })
}

/** The items up to `before` (else the last): back to the first with `whole`, to `since`, or else one page. */
function itemsAnswer({ items, pageSize }: FakeThread, query: URLSearchParams): Response {
  const [before, since] = [query.get("before"), query.get("since")]
  const indexOf = (id: string) => items.findIndex((item) => item.id === id)
  const end = before === null ? items.length : indexOf(before)
  const isWhole = pageSize === undefined || query.get("whole") === "true"
  const pageStart = isWhole ? 0 : since === null ? end - pageSize : indexOf(since)
  const start = Math.max(0, pageStart)
  const earlierToolNames = items.slice(0, start).flatMap((item) => item.type === "tool_call" ? [item.name] : [])
  const earlier = start > 0 ? { before: items[start].id, toolNames: earlierToolNames } : null
  return json({ items: items.slice(start, end), earlier })
}

function threadRoute(thread: FakeThread, route: string, { method, query, body }: FakeRequest): Response {
  if (method === "POST" && route === "/remove-turn") return removeTurn(thread, body as { turn: TurnId })
  if (method !== "GET") return NO_CONTENT()
  switch (route) {
    case "/pending": return thread.pending === null ? UNSUPPORTED() : json(thread.pending ?? [])
    case "/tool-status": return json({ lines: thread.toolStatus ?? [] })
    case "/context-breakdown": return thread.contextBreakdown ? json(thread.contextBreakdown) : UNSUPPORTED()
    case "": return json(thread.summary)
    case "/items": return itemsAnswer(thread, new URLSearchParams(query))
    case "/checkpoints": return json(thread.checkpoints ?? [])
    case "/ui-parts": return json({ parts: thread.uiParts ?? [] })
    case "/side-questions": return json([])
    case "/commands": return json([])
    case "/secrets": return json({ requests: thread.secrets ?? [] })
    case "/usage": return thread.usage ? json(thread.usage) : json({ detail: "no usage" }, 404)
  }
  return json({ detail: `unknown route ${route}` }, 404)
}

/** The JSON the client gzipped, as it does from 2 KB on. */
function inflated(body: BodyInit) {
  return new Response(new Response(body).body!.pipeThrough(new DecompressionStream("gzip"))).json()
}

async function fakeFetch(input: RequestInfo | URL, init?: RequestInit): Promise<Response> {
  const url = new URL(String(input))
  const path = url.pathname.replace(/^.*\/api/, "")
  const method = init?.method ?? "GET"
  const isGzipped = new Headers(init?.headers).get("Content-Encoding") === "gzip"
  const body = isGzipped ? await inflated(init!.body!) : typeof init?.body === "string" ? JSON.parse(init.body) : null
  const request: FakeRequest = { method, path, query: url.search.slice(1), body }
  backend.requests.push(request)
  if (path === "/threads/harnesses") return backend.harnessesError ? json({ detail: backend.harnessesError }, 503) : json(backend.harnesses)
  if (path === "/threads/defaults") return json(THREAD_DEFAULTS)
  if (path === "/threads/branches") return json(null)
  if (path === "/threads" && method === "POST") return (backend.create ?? createDefault)(body)
  if (path === "/threads") return json([...backend.threads.values()].map((thread) => thread.summary))
  if (path.startsWith("/threads/legacy/")) return json({ items: [], complete: true })
  if (path.startsWith("/pi/files")) return json({ files: [] })
  const [, threadId, route = ""] = path.match(/^\/threads\/([^/]+)(\/.+)?$/) ?? []
  const thread = threadId ? backend.threads.get(decodeURIComponent(threadId)) : undefined
  if (!thread) return json({ detail: `unknown ${path}` }, 404)

  const kitAnswer = threadRoute(thread, route, request)
  const chosenAnswer = await backend.answers.get(`${method} ${route}`)?.(kitAnswer, request)
  init?.signal?.throwIfAborted()
  return chosenAnswer ?? kitAnswer
}

export function installFakeThreadBackend() {
  vi.stubGlobal("WebSocket", ThreadSocket)
  vi.stubGlobal("fetch", vi.fn(fakeFetch))
  if (typeof document !== "undefined") return
  // The platform's online and focus signals listen on both, the only DOM a live thread needs
  vi.stubGlobal("window", new EventTarget())
  vi.stubGlobal("document", new EventTarget())
}

export function resetFakeThreadBackend() {
  dropRestingThreads()
  backend.threads.clear()
  backend.requests.length = 0
  backend.create = null
  backend.harnessesError = null
  backend.answers.clear()
  backend.areSubscriptionsHeld = false
}

function isThreadSocket(socket: FakeSocket): socket is ThreadSocket {
  return socket instanceof ThreadSocket && new URL(socket.url).pathname.endsWith(THREAD_SOCKET_PATH)
}

/** The page's thread socket, opened; other sockets of the page (factory change notices) are passed over. */
export function socket(): ThreadSocket {
  const current = FakeSocket.instances.findLast(isThreadSocket)
  if (!current || current.readyState === FakeSocket.CLOSED) {
    throw new Error("the page has no thread socket: the client has not (re)connected yet")
  }
  if (current.readyState === FakeSocket.CONNECTING) current.open()
  return current
}

/** The bodies of the requests made to `method path`. */
export function bodiesOf(method: string, path: string): unknown[] {
  return backend.requests.filter((request) => request.method === method && request.path === path).map((request) => request.body)
}

/** The threads whose `route` (`/items`) was read, one entry per read. */
export function threadReads(route: string): string[] {
  return backend.requests.flatMap(({ method, path }) => {
    const [, threadId, readRoute] = path.match(/^\/threads\/([^/]+)(\/.+)$/) ?? []
    return method === "GET" && readRoute === route ? [threadId] : []
  })
}
