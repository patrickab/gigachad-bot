// The page's one WebSocket for agent threads (`WS /api/threads/ws`, contract threads-http-api), shared by every watched thread.
// - The socket runs on the shared stream core (`connection.ts`): backoff, connection state, idle close after 2 s so a remount
//   reuses it; every open, the first too, tells the observers (`onOpen`: frames sent before are lost): lists re-read,
//   threads are not reloaded, they resume from their cursors; only the server's `resync` frame (the engine refused the
//   thread's cursor: expired or invalid) reloads a thread, so a refused cursor is never retried
// - Per-thread resume lives here, not in the core (one cursor per stream there): each thread keeps its last event cursor and
//   every open resubscribes with it, so the engine replays exactly what was missed
// - Nothing is read on sending `subscribe`, only on the server's `subscribed` answer (contract thread-subscribed-frame): the
//   backend listens to the engine from then on, so no event falls between the read and the stream
// - `subscribed` with `resumed: false` (no cursor: the first subscribe, after `resync`, a reopen before any event) asks the
//   subscriber to `onReload`: it reads `items`. Until then events move no cursor, as a late frame of an earlier
//   subscription would otherwise let a never-read thread resume
// - UI parts, status lines and secret requests live outside the engine's events and are not replayed: every `subscribed`
//   tells the subscriber (by `onReload`, or if `resumed` by its change callbacks) and the observers to read them again
// - An `error` frame is a drop of that thread: it resubscribes from its cursor with the same backoff, while the thread
//   reads `reconnecting`
// - `liveThread.ts` is the one per-thread subscriber (events, summary, `ui_parts_changed`, `tool_status_changed`,
//   `tool_notice`); lists observe `threads_changed`
//   and `features/threads/useThreadSecrets.ts` observes `secrets_changed` and subscribes through `observeThreadSocket`
// - `asks_changed` and `decided_changed` (contract decision-push) name no thread: only observers see them, and the views
//   that follow them hold the socket (`hooks/useOpenAsks.ts`)
import { threadsSocketUrl } from "../urls"
import type { Cursor, EngineEvent, ThreadClientFrame, ThreadId, ThreadServerFrame, ToolNotice } from "@/lib/domain/threads"
import { createReconnectingStream, type ConnectionState, type StreamLink, type StreamTransport } from "./connection"
import { openWebSocket } from "./transports"

export interface ThreadSubscriber {
  onEvent: (event: EngineEvent) => void
  /** A subscription without a cursor stands: everything before now must be read from `items`. */
  onReload: () => void
  /** The thread's summary may have changed (`threads_changed`, or frames lost while the socket was down). */
  onSummaryChanged: () => void
  /** The thread's UI-only parts may have changed (`ui_parts_changed`, or a resubscribe from a cursor). */
  onUiPartsChanged: () => void
  /** The thread's tool-server status lines may have changed (`tool_status_changed`, or a resubscribe from a cursor). */
  onToolStatusChanged?: () => void
  /** A tool server raised a notice on the thread (`tool_notice`). */
  onToolNotice?: (notice: ToolNotice) => void
  /** The subscription failed (404 not owned or unknown, 503 engine down); it is retried from the cursor. */
  onError: (status: number, message: string) => void
  onConnection: (state: ConnectionState) => void
}

/** Sees the socket's traffic without subscribing a thread. */
export interface SocketObserver {
  onThreadsChanged?: (threadIds: ThreadId[]) => void
  /** The thread's open secret requests changed. Only arrives for a subscribed thread. */
  onSecretsChanged?: (threadId: ThreadId) => void
  /** The thread's subscription stands: frames sent before now may not have been delivered. */
  onSubscribed?: (threadId: ThreadId) => void
  /** The socket opened, for the first time or after a drop: whatever changed before was announced to nobody here. */
  onOpen?: () => void
  onAsksChanged?: () => void
  onDecidedChanged?: () => void
}

interface WatchedThread {
  subscriber: ThreadSubscriber
  cursor?: Cursor
  /** `onReload` was called since the watch began or the last `resync`: only then do events move the cursor. */
  hasReloaded: boolean
  failedAttempts: number
  retryTimer?: ReturnType<typeof setTimeout>
}

const BACKOFF = { initialMs: 500, maxMs: 3_000 }
const IDLE_CLOSE_MS = 2_000
const NOT_FOUND_STATUS = 404 // not owned or unknown: retrying cannot help

const watchedThreads = new Map<ThreadId, WatchedThread>()
const observers = new Set<SocketObserver>()
/** The socket once it opened, null while connecting or down. */
let openSocket: WebSocket | null = null
let holds = 0
let releaseStream: (() => void) | null = null

function send(frame: ThreadClientFrame) {
  openSocket?.send(JSON.stringify(frame))
}

function retryDelayMs(failedAttempts: number): number {
  return Math.min(BACKOFF.initialMs * 2 ** (failedAttempts - 1), BACKOFF.maxMs)
}

/** The thread's connection: the socket's, or `reconnecting` while its own resubscribe is pending on an open socket. */
function threadConnection(watched: WatchedThread): ConnectionState {
  const socketState = threadStream.state()
  const isThreadRetrying = watched.retryTimer !== undefined
  return socketState === "open" && isThreadRetrying ? "reconnecting" : socketState
}

function cancelRetry(watched: WatchedThread) {
  clearTimeout(watched.retryTimer)
  watched.retryTimer = undefined
}

/** Subscribe `threadId` from its last cursor, or from now on when it has none. Sends only while open. */
function sendSubscribe(threadId: ThreadId, { cursor }: WatchedThread) {
  send(cursor === undefined ? { type: "subscribe", threadId } : { type: "subscribe", threadId, cursor })
}

/** Read what the standing subscription of `threadId` does not deliver. */
function readSubscribedThread(threadId: ThreadId, watched: WatchedThread, isResumed: boolean) {
  const { subscriber } = watched
  if (isResumed) {
    subscriber.onSummaryChanged()
    subscriber.onUiPartsChanged()
    subscriber.onToolStatusChanged?.()
  } else {
    watched.hasReloaded = true
    subscriber.onReload()
  }
  for (const observer of observers) observer.onSubscribed?.(threadId)
}

/** The engine stream of `threadId` broke: resubscribe from its cursor after the backoff. */
function retryThread(threadId: ThreadId, watched: WatchedThread) {
  cancelRetry(watched)
  watched.failedAttempts += 1
  watched.retryTimer = setTimeout(() => {
    watched.retryTimer = undefined
    sendSubscribe(threadId, watched)
    watched.subscriber.onConnection(threadConnection(watched))
  }, retryDelayMs(watched.failedAttempts))
  watched.subscriber.onConnection(threadConnection(watched))
}

function receiveThreadFrame(frame: Extract<ThreadServerFrame, { threadId: ThreadId }>) {
  const watched = watchedThreads.get(frame.threadId)
  if (!watched) return
  switch (frame.type) {
    case "subscribed":
      return readSubscribedThread(frame.threadId, watched, frame.resumed)
    case "event":
      if (watched.hasReloaded) watched.cursor = frame.event.cursor
      watched.failedAttempts = 0
      return watched.subscriber.onEvent(frame.event)
    case "ui_parts_changed":
      return watched.subscriber.onUiPartsChanged()
    case "tool_status_changed":
      return watched.subscriber.onToolStatusChanged?.()
    case "tool_notice":
      return watched.subscriber.onToolNotice?.(frame.notice)
    case "resync":
      watched.cursor = undefined
      watched.hasReloaded = false
      return sendSubscribe(frame.threadId, watched)
    case "error":
      watched.subscriber.onError(frame.status, frame.message)
      // The subscriber may have left on the error
      if (frame.status === NOT_FOUND_STATUS || watchedThreads.get(frame.threadId) !== watched) return
      return retryThread(frame.threadId, watched)
  }
}

function receive(frame: ThreadServerFrame) {
  if (frame.type === "asks_changed") {
    for (const observer of observers) observer.onAsksChanged?.()
    return
  }
  if (frame.type === "decided_changed") {
    for (const observer of observers) observer.onDecidedChanged?.()
    return
  }
  if (frame.type === "threads_changed") {
    for (const observer of observers) observer.onThreadsChanged?.(frame.threadIds)
    for (const threadId of frame.threadIds) watchedThreads.get(threadId)?.subscriber.onSummaryChanged()
    return
  }
  if (frame.type === "secrets_changed") {
    for (const observer of observers) observer.onSecretsChanged?.(frame.threadId)
    return
  }
  receiveThreadFrame(frame)
}

function openThreadSocket(_cursor: null, link: StreamLink<ThreadServerFrame, never>): StreamTransport {
  const socket = openWebSocket(threadsSocketUrl(), (data) =>
    link.deliver(JSON.parse(String(data)) as ThreadServerFrame))
  socket.onopen = () => {
    openSocket = socket
    // The resubscribes go out before the reactions to the open (the core's state, observers' `onOpen`)
    for (const [threadId, watched] of watchedThreads) {
      cancelRetry(watched)
      sendSubscribe(threadId, watched)
    }
    link.opened()
    for (const observer of observers) observer.onOpen?.()
  }
  socket.onclose = () => {
    if (openSocket === socket) openSocket = null
    link.dropped()
  }
  return {
    close() {
      if (openSocket === socket) openSocket = null
      socket.onopen = socket.onmessage = socket.onclose = null
      socket.close()
    },
  }
}

const threadStream = createReconnectingStream<ThreadServerFrame>({
  connect: openThreadSocket,
  backoff: BACKOFF,
  idleCloseMs: IDLE_CLOSE_MS,
})

threadStream.subscribeState(() => {
  for (const watched of watchedThreads.values()) watched.subscriber.onConnection(threadConnection(watched))
})

/** Keep the socket connected; returns the release. The last release lets the core close it after the idle delay. */
function holdSocket(): () => void {
  holds += 1
  releaseStream ??= threadStream.subscribe({ onFrame: receive })
  let isHeld = true
  return () => {
    if (!isHeld) return
    isHeld = false
    holds -= 1
    if (holds > 0) return
    releaseStream?.()
    releaseStream = null
  }
}

/** Whether `threads_changed` frames arrive now: a change made while the socket is not open is announced to nobody here. */
export function isThreadSocketOpen(): boolean {
  return openSocket !== null
}

/** Watch one thread: subscribes it now or once connected. Returns the unsubscribe, which also forgets its cursor. */
export function subscribeThread(threadId: ThreadId, subscriber: ThreadSubscriber): () => void {
  const previous = watchedThreads.get(threadId)
  if (previous) cancelRetry(previous)
  const watched: WatchedThread = { subscriber, hasReloaded: false, failedAttempts: 0 }
  watchedThreads.set(threadId, watched)
  const release = holdSocket()
  subscriber.onConnection(threadConnection(watched))
  sendSubscribe(threadId, watched)
  return () => {
    if (watchedThreads.get(threadId) === watched) {
      cancelRetry(watched)
      watchedThreads.delete(threadId)
      send({ type: "unsubscribe", threadId })
    }
    release()
  }
}

/** Watch the socket's traffic. With `hold` the socket also stays connected while no thread is subscribed. Returns the unobserve. */
export function observeThreadSocket(observer: SocketObserver, { hold = false }: { hold?: boolean } = {}): () => void {
  observers.add(observer)
  const release = hold ? holdSocket() : null
  let isObserving = true
  return () => {
    if (!isObserving) return
    isObserving = false
    observers.delete(observer)
    release?.()
  }
}
