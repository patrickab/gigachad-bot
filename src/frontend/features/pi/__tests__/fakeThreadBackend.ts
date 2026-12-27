// A fake of the backend's agent-thread routes and the page's thread socket, for views that hold live threads (Pi tab tests).
// Install it with `vi.stubGlobal` through `installFakeThreadBackend`; every test resets it with `resetFakeThreadBackend`.
// - `POST /remove-turn` drops the items of the turn and every later one (by first appearance in `items`), unless a dry run
// - `GET /context-breakdown` answers 409 for a thread without `contextBreakdown`, as for a harness that lacks it
// - `GET /threads/defaults` answers `THREAD_DEFAULTS`; a thread posted without a model starts on it, as the backend's resolver would
// - `PI_HARNESS`, `PI_MODEL_PROPS` and `PI_TAB` are what a mounted `PiTab` needs from the app around it
import { act } from "@testing-library/react"
import { vi } from "vitest"
import { dropRestingThreads } from "@/lib/client"
import { DEFAULT_TAB_CONFIG } from "@/contexts/SettingsContext"
import type { TabContextValue } from "@/contexts/TabContext"
import type {
  ContextBreakdown, EngineEvent, Harness, ThreadDefaults, ThreadServerFrame, ThreadSummary, ThreadUsage, TranscriptItem, TurnId,
} from "@/lib/domain/threads"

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

  send(data: string) {
    const { type, threadId, cursor } = JSON.parse(data)
    if (type === "subscribe") this.frame({ type: "subscribed", threadId, resumed: cursor !== undefined })
  }

  close() {}

  open() {
    this.readyState = FakeSocket.OPEN
    act(() => this.onopen?.())
  }

  emit(threadId: string, event: EventBody) {
    cursor += 1
    const frame = { type: "event", threadId, event: { ...event, cursor: `c${cursor}`, session: threadId, at: AT } }
    this.frame(frame as ThreadServerFrame)
  }

  /** Deliver a frame as the backend sends it, e.g. `tool_status_changed` or `tool_notice`. */
  frame(frame: ThreadServerFrame) {
    act(() => this.onmessage?.({ data: JSON.stringify(frame) }))
  }
}

export interface FakeThread {
  summary: ThreadSummary
  items: TranscriptItem[]
  usage?: ThreadUsage
  /** `GET /context-breakdown`; absent: 409 (unsupported). */
  contextBreakdown?: ContextBreakdown
}

export interface FakeRequest {
  method: string
  path: string
  body: unknown
}

/** What the fake resolver gives a new thread in any cwd. */
export const THREAD_DEFAULTS: ThreadDefaults = { harness: "pi-bare", model: "anthropic/claude-haiku-4-5", thinking: "low", modelPlace: "role" }

export const PI_HARNESS: Harness = {
  id: "pi-bare", label: "Pi", capabilities: [], available: true,
  models: [{ id: "anthropic/claude", label: "Claude", contextWindow: 200000, thinkingLevels: ["off", "medium", "high"] }],
}

export const PI_MODEL_PROPS = {
  models: { ollama: [], providers: [], defaults: { small_model: "", vision_model: "" }, tab_order: [], unavailable: [] },
  onProvidersChange: async () => {}, onDefaultsChange: async () => {}, placement: "below" as const,
}

const noop = () => {}

export const PI_TAB: TabContextValue = {
  tab: { id: "tab-1", chatId: "c1", historyFile: null, title: null, config: DEFAULT_TAB_CONFIG, projectSlug: null, chatProjectSlug: null, workspaceItem: null, itemHidden: false },
  isActive: true,
  setModeLabel: noop, updateConfig: noop, hideItem: noop, dropItem: noop, setWorkspaceItem: noop, setHistoryFile: noop, setTitle: noop,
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
}

export function threadSummary(threadId: string, overrides: Partial<ThreadSummary> = {}): ThreadSummary {
  return {
    threadId, title: null, cwd: "/w/repo", harness: "pi-bare", model: { harness: "pi-bare", model: "anthropic/claude", thinking: "medium" }, role: null,
    createdAt: AT, updatedAt: AT, status: "idle", archived: false, pinned: false, isReadOnly: false, parentThreadId: null, imported: null, ...overrides,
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

function createDefault({ cwd, model: picked }: NewThreadBody): Promise<Response> {
  const model = picked ?? THREAD_DEFAULTS
  const summary = threadSummary("t-new", { cwd, model, harness: model.harness })
  backend.threads.set(summary.threadId, { summary, items: [] })
  return Promise.resolve(json(summary))
}

const UNSUPPORTED = () => json({ detail: "unsupported" }, 409)

/** The turns of `items` from `turn` on, in order of first appearance. */
function turnsFrom(items: TranscriptItem[], turn: TurnId): TurnId[] {
  const turns = [...new Set(items.map((item) => item.turn))]
  const index = turns.indexOf(turn)
  return index < 0 ? [] : turns.slice(index)
}

function removeTurn(thread: FakeThread, body: { turn: TurnId; dryRun?: boolean }): Response {
  const droppedTurns = turnsFrom(thread.items, body.turn)
  if (droppedTurns.length === 0) return json({ detail: `unknown turn ${body.turn}` }, 404)
  if (!body.dryRun) thread.items = thread.items.filter((item) => !droppedTurns.includes(item.turn))
  return json({ droppedTurns })
}

function threadRoute(thread: FakeThread, rest: string, method: string, body: unknown): Response {
  if (method === "POST" && rest === "/remove-turn") return removeTurn(thread, body as { turn: TurnId; dryRun?: boolean })
  if (method === "POST") return NO_CONTENT()
  switch (rest) {
    case "/pending": return json([])
    case "/tool-status": return json({ lines: [] })
    case "/context-breakdown": return thread.contextBreakdown ? json(thread.contextBreakdown) : UNSUPPORTED()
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

/** The JSON the client gzipped, as it does from 2 KB on. */
function inflated(body: BodyInit) {
  return new Response(new Response(body).body!.pipeThrough(new DecompressionStream("gzip"))).json()
}

async function fakeFetch(input: RequestInfo | URL, init?: RequestInit): Promise<Response> {
  const path = new URL(String(input)).pathname.replace(/^.*\/api/, "")
  const method = init?.method ?? "GET"
  const isGzipped = new Headers(init?.headers).get("Content-Encoding") === "gzip"
  const body = isGzipped ? await inflated(init!.body!) : typeof init?.body === "string" ? JSON.parse(init.body) : null
  backend.requests.push({ method, path, body })
  if (path === "/threads/harnesses") return backend.harnessesError ? json({ detail: backend.harnessesError }, 503) : json(backend.harnesses)
  if (path === "/threads/defaults") return json(THREAD_DEFAULTS)
  if (path === "/threads/branches") return json(null)
  if (path === "/threads" && method === "POST") return (backend.create ?? createDefault)(body)
  if (path === "/threads") return json([...backend.threads.values()].map((thread) => thread.summary))
  if (path.startsWith("/threads/legacy/")) return json({ items: [], complete: true })
  if (path.startsWith("/pi/files")) return json({ files: [] })
  const [, threadId, rest = ""] = path.match(/^\/threads\/([^/]+)(\/[a-z-]+)?$/) ?? []
  const thread = threadId ? backend.threads.get(decodeURIComponent(threadId)) : undefined
  return thread ? threadRoute(thread, rest, method, body) : json({ detail: `unknown ${path}` }, 404)
}

export function installFakeThreadBackend() {
  vi.stubGlobal("WebSocket", FakeSocket)
  vi.stubGlobal("fetch", vi.fn(fakeFetch))
}

export function resetFakeThreadBackend() {
  dropRestingThreads()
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
