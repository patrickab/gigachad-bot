// The live connection of agent threads, one WebSocket for all: each watched thread gets its events and resumes after a drop
// where it stopped, and observers hear what changed in any thread.
import { threadsSocketUrl } from "../urls"
import type { Cursor, EngineEvent, ThreadClientFrame, ThreadId, ThreadServerFrame, ToolNotice } from "@/lib/domain/threads"
import { createReconnectingStream, type ConnectionState, type StreamLink, type StreamTransport } from "./connection"
import { openWebSocket } from "./transports"

export interface ThreadSubscriber {
  onEvent: (event: EngineEvent) => void
  /** Events arrive from now on: everything before must be read from the thread's items. */
  onReload: () => void
  /** The thread's summary may have changed, also while the connection was down. */
  onSummaryChanged: () => void
  /** The parts only the UI shows may have changed, also while the connection was down. */
  onUiPartsChanged: () => void
  /** The status lines of the thread's tool servers may have changed, also while the connection was down. */
  onToolStatusChanged?: () => void
  onToolNotice?: (notice: ToolNotice) => void
  /** The subscription failed: 404 (not owned or unknown) is final, any other status, such as 503 (engine down), is retried. */
  onError: (status: number, message: string) => void
  onConnection: (state: ConnectionState) => void
}

/** Hears what changes in any thread. */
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
  /** Until `onReload` events move no cursor: a late frame of an earlier subscription would let a never-read thread resume. */
  hasReloaded: boolean
  failedAttempts: number
  retryTimer?: ReturnType<typeof setTimeout>
}

const BACKOFF = { initialMs: 500, maxMs: 3_000 }
const IDLE_CLOSE_MS = 2_000
const NOT_FOUND_STATUS = 404

const watchedThreads = new Map<ThreadId, WatchedThread>()
const observers = new Set<SocketObserver>()
let openSocket: WebSocket | null = null
let holds = 0
let releaseStream: (() => void) | null = null

function send(frame: ThreadClientFrame) {
  openSocket?.send(JSON.stringify(frame))
}

function retryDelayMs(failedAttempts: number): number {
  return Math.min(BACKOFF.initialMs * 2 ** (failedAttempts - 1), BACKOFF.maxMs)
}

/** The socket's state, or `reconnecting` while the thread's own subscription is retried on an open socket. */
function threadConnection(watched: WatchedThread): ConnectionState {
  const socketState = threadStream.state()
  const isThreadRetrying = watched.retryTimer !== undefined
  return socketState === "open" && isThreadRetrying ? "reconnecting" : socketState
}

function cancelRetry(watched: WatchedThread) {
  clearTimeout(watched.retryTimer)
  watched.retryTimer = undefined
}

/** Subscribe `threadId` from its last cursor, or from now on when it has none. Does nothing while the socket is not open. */
function sendSubscribe(threadId: ThreadId, { cursor }: WatchedThread) {
  send(cursor === undefined ? { type: "subscribe", threadId } : { type: "subscribe", threadId, cursor })
}

/** Have everyone read what the subscription of `threadId` does not replay. */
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
    // Read only now, not on sending `subscribe`: from here on no event falls between the read and the stream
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
    // The engine refused the cursor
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

/** Keep the socket connected; returns the release. */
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

/** Whether changes are heard now: one made while the socket is not open is announced to nobody here. */
export function isThreadSocketOpen(): boolean {
  return openSocket !== null
}

/** Watch one thread, in place of its earlier subscriber. Returns the unsubscribe, after which a new watch reloads it. */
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

/** Hear of changes in any thread while a thread is watched, with `hold` also otherwise. Returns the unobserve. */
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
