// The page's one WebSocket for agent threads (`WS /api/threads/ws`, contract threads-http-api), shared by every watched thread.
// - Keeps each thread's last event cursor: a reconnect resubscribes with it, so the engine replays exactly what was missed
// - A subscribe without a cursor (the first, after a `resync`, or a reconnect before any event) asks the subscriber to
//   `onReload`: it reads `items` after the subscribe is sent, so no event falls between the two
// - Reconnects with backoff while anything is subscribed or held; closes shortly after the last leaves, so a remount keeps it
// - `liveThread.ts` is the one per-thread subscriber (events, summary and `ui_parts_changed`); lists observe `threads_changed` and `useThreadSecrets.ts` observes
//   `secrets_changed` and cursorless subscribes through `observeThreadSocket`
import { threadsSocketUrl } from "@/lib/backend/urls"
import type { Cursor, EngineEvent, ThreadClientFrame, ThreadId, ThreadServerFrame } from "@/lib/domain/threads"

export type SocketStatus = { kind: "connecting" } | { kind: "open" } | { kind: "closed"; reason: string }

export interface ThreadSubscriber {
  onEvent: (event: EngineEvent) => void
  /** Subscribed without a cursor: everything before now must be read from `items`. */
  onReload: () => void
  /** The thread's summary may have changed (`threads_changed`, or frames lost while the socket was down). */
  onSummaryChanged: () => void
  /** The thread's UI-only parts changed (`ui_parts_changed`). */
  onUiPartsChanged: () => void
  /** The subscribe was refused: 404 not owned or unknown, 503 engine down. */
  onError: (status: number, message: string) => void
  onStatus: (status: SocketStatus) => void
}

/** Sees the socket's traffic without subscribing a thread. */
export interface SocketObserver {
  onThreadsChanged?: (threadIds: ThreadId[]) => void
  /** The thread's open secret requests changed. Only arrives for a subscribed thread. */
  onSecretsChanged?: (threadId: ThreadId) => void
  /** The thread was subscribed without a cursor: frames before now were not delivered. */
  onSubscribedWithoutCursor?: (threadId: ThreadId) => void
  /** The socket (re)opened: frames sent while it was down are lost. */
  onOpen?: () => void
}

const RETRY_MIN_MS = 500
const RETRY_MAX_MS = 10_000
const IDLE_CLOSE_MS = 2_000

const subscribers = new Map<ThreadId, ThreadSubscriber>()
const cursors = new Map<ThreadId, Cursor>()
const observers = new Set<SocketObserver>()
/** Observers that keep the socket open with no thread subscribed. */
let holds = 0
let socket: WebSocket | null = null
let status: SocketStatus = { kind: "closed", reason: "Not connected" }
let retryMs = RETRY_MIN_MS
let retryTimer: ReturnType<typeof setTimeout> | undefined
let idleTimer: ReturnType<typeof setTimeout> | undefined

function isIdle(): boolean {
  return subscribers.size === 0 && holds === 0
}

function isOpen(): boolean {
  return socket !== null && socket.readyState === WebSocket.OPEN
}

function setStatus(next: SocketStatus) {
  status = next
  for (const subscriber of subscribers.values()) subscriber.onStatus(next)
}

function send(frame: ThreadClientFrame) {
  socket?.send(JSON.stringify(frame))
}

/** Subscribe `threadId` from its last cursor, or from now on with a reload when it has none. Only while open. */
function sendSubscribe(threadId: ThreadId, subscriber: ThreadSubscriber) {
  const cursor = cursors.get(threadId)
  send(cursor === undefined ? { type: "subscribe", threadId } : { type: "subscribe", threadId, cursor })
  if (cursor !== undefined) return subscriber.onSummaryChanged()
  subscriber.onReload()
  for (const observer of observers) observer.onSubscribedWithoutCursor?.(threadId)
}

function receive(frame: ThreadServerFrame) {
  if (frame.type === "threads_changed") {
    for (const observer of observers) observer.onThreadsChanged?.(frame.threadIds)
    for (const threadId of frame.threadIds) subscribers.get(threadId)?.onSummaryChanged()
    return
  }
  if (frame.type === "secrets_changed") {
    for (const observer of observers) observer.onSecretsChanged?.(frame.threadId)
    return
  }
  const subscriber = subscribers.get(frame.threadId)
  if (!subscriber) return
  switch (frame.type) {
    case "event":
      cursors.set(frame.threadId, frame.event.cursor)
      return subscriber.onEvent(frame.event)
    case "ui_parts_changed":
      return subscriber.onUiPartsChanged()
    case "resync":
      cursors.delete(frame.threadId)
      return sendSubscribe(frame.threadId, subscriber)
    case "error":
      return subscriber.onError(frame.status, frame.message)
  }
}

function connect() {
  if (socket) return
  clearTimeout(retryTimer)
  retryTimer = undefined
  setStatus({ kind: "connecting" })
  const opened = new WebSocket(threadsSocketUrl())
  socket = opened
  opened.onopen = () => {
    retryMs = RETRY_MIN_MS
    setStatus({ kind: "open" })
    for (const [threadId, subscriber] of subscribers) sendSubscribe(threadId, subscriber)
    for (const observer of observers) observer.onOpen?.()
  }
  opened.onmessage = (message) => receive(JSON.parse(String(message.data)) as ThreadServerFrame)
  opened.onclose = (event) => {
    socket = null
    if (isIdle()) return setStatus({ kind: "closed", reason: event.reason || "Disconnected" })
    setStatus({ kind: "connecting" })
    retryTimer = setTimeout(connect, retryMs)
    retryMs = Math.min(retryMs * 2, RETRY_MAX_MS)
  }
}

function closeWhenIdle() {
  clearTimeout(idleTimer)
  idleTimer = setTimeout(() => {
    idleTimer = undefined
    if (!isIdle()) return
    clearTimeout(retryTimer)
    retryTimer = undefined
    const closing = socket
    socket = null
    if (closing) {
      closing.onclose = null
      closing.close()
    }
    status = { kind: "closed", reason: "Not connected" }
  }, IDLE_CLOSE_MS)
}

function keepOpen() {
  clearTimeout(idleTimer)
  idleTimer = undefined
  connect()
}

// The network returned: reconnect now instead of waiting out the backoff
if (typeof window !== "undefined") window.addEventListener("online", () => { if (retryTimer !== undefined) connect() })

/** Watch one thread: subscribes it now or once connected. Returns the unsubscribe, which also forgets its cursor. */
export function subscribeThread(threadId: ThreadId, subscriber: ThreadSubscriber): () => void {
  subscribers.set(threadId, subscriber)
  cursors.delete(threadId)
  subscriber.onStatus(status)
  if (isOpen()) sendSubscribe(threadId, subscriber)
  else keepOpen()
  return () => {
    if (subscribers.get(threadId) !== subscriber) return
    subscribers.delete(threadId)
    cursors.delete(threadId)
    if (isOpen()) send({ type: "unsubscribe", threadId })
    if (isIdle()) closeWhenIdle()
  }
}

/** Watch the socket's traffic. With `hold` the socket also stays connected while no thread is subscribed. Returns the unobserve. */
export function observeThreadSocket(observer: SocketObserver, { hold = false }: { hold?: boolean } = {}): () => void {
  observers.add(observer)
  if (hold) {
    holds += 1
    keepOpen()
  }
  let isObserving = true
  return () => {
    if (!isObserving) return
    isObserving = false
    observers.delete(observer)
    if (!hold) return
    holds -= 1
    if (isIdle()) closeWhenIdle()
  }
}
