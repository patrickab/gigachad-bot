// The shared core of the stream clients: a connection that is open while someone subscribes, reconnects after a drop and
// resumes where it stopped, and the connection state of each stream and of all together. A connection that fell silent
// counts as dropped.
import { onForeground, onOffline, onOnline } from "../setup"

export type ConnectionState = "connecting" | "open" | "reconnecting" | "offline"

/** Consecutive failed attempts after which a stream reads `offline`. */
export const MAX_FAILED_ATTEMPTS = 3

/** Delay before the first retry, doubled per failed attempt up to `maxMs`. */
export interface Backoff {
  initialMs: number
  maxMs: number
}

// A backend restart is over within seconds: a longer wait only delays the page's recovery
const DEFAULT_BACKOFF: Backoff = { initialMs: 500, maxMs: 3_000 }

/** The wait before the next attempt after `failedAttempts` (from 1) in a row. */
export function retryDelayMs(failedAttempts: number, { initialMs, maxMs }: Backoff = DEFAULT_BACKOFF): number {
  return Math.min(initialMs * 2 ** (failedAttempts - 1), maxMs)
}

/** The type of the message by which the backend shows every 15 s that a connection lives. */
export const HEARTBEAT_TYPE = "ping"

/** Silence after which a connection is suspected: a heartbeat is overdue. */
const SUSPICIOUS_SILENCE_MS = 25_000
/**
 * How long a suspected connection has to show life before it is dropped. Longer than the time between two heartbeats: after
 * a sleep or a frozen tab the silence looks long, and the next message of a healthy connection is still to come.
 */
const LAST_CHANCE_MS = 20_000

const STATE_SEVERITY: Record<ConnectionState, number> = { open: 0, connecting: 1, reconnecting: 2, offline: 3 }

/** How a transport reports on its connection; ignored once that connection is closed. */
export interface StreamLink<Frame, Cursor> {
  /** The connection is up. Repeated calls do nothing. */
  opened(): void
  /** A message of this type arrived, whatever it says. */
  heard(messageType?: unknown): void
  /** Hand `frame` to every subscriber, unless its `cursor` is not after the last delivered one. */
  deliver(frame: Frame, cursor?: Cursor): void
  /** Move the cursor without a frame (a head the server announces); never moves it back. */
  advance(cursor: Cursor): void
  /** The server cannot replay from the cursor: forget it and signal `resync` to every subscriber. */
  resync(): void
  /** The connection broke: it is closed and opened again after a delay while anyone subscribes. */
  dropped(): void
}

export interface StreamTransport {
  close(): void
  /** In place of `link.dropped()` when the connection fell silent: reports the drop, and leaves what would stay dead. */
  breakOff?(): void
}

export interface StreamDefinition<Frame, Cursor> {
  /** Open one connection, through `transports.ts`, that resumes after `cursor` (null: none known, or a stream without cursors). */
  connect(cursor: Cursor | null, link: StreamLink<Frame, Cursor>): StreamTransport
  /** Whether `cursor` comes after `previous`; without it cursors are opaque and every frame is delivered. */
  isAfter?(cursor: Cursor, previous: Cursor): boolean
  backoff?: Backoff
  /** Keep the connection this long after the last unsubscribe, so a remount reuses it. */
  idleCloseMs?: number
}

export interface StreamSubscriber<Frame> {
  onFrame(frame: Frame): void
  /** Frames were missed and cannot be replayed: read the state again. Also after a drop of a stream without a cursor. */
  onResync?(): void
}

export interface ConnectionStateSource {
  state(): ConnectionState
  subscribeState(listener: (state: ConnectionState) => void): () => void
}

export interface ReconnectingStream<Frame, Cursor> extends ConnectionStateSource {
  /** Receive frames from now on. Returns the unsubscribe. */
  subscribe(subscriber: StreamSubscriber<Frame>): () => void
  /** The last delivered or advanced cursor, null when none is known. */
  cursor(): Cursor | null
}

// Only streams with subscribers have an entry
const activeStreamStates = new Map<object, ConnectionState>()
const aggregateListeners = new Set<(state: ConnectionState) => void>()
let lastAggregateState: ConnectionState = "open"

/** The worst state among streams with subscribers, `open` when none has any. */
export function connectionState(): ConnectionState {
  let worst: ConnectionState = "open"
  for (const state of activeStreamStates.values()) if (STATE_SEVERITY[state] > STATE_SEVERITY[worst]) worst = state
  return worst
}

/** Call `listener` whenever `connectionState()` changes. Returns the unsubscribe. */
export function subscribeConnectionState(listener: (state: ConnectionState) => void): () => void {
  aggregateListeners.add(listener)
  return () => {
    aggregateListeners.delete(listener)
  }
}

/** Count `state` into `connectionState()`; null: the stream no longer counts. */
function reportStreamState(stream: object, state: ConnectionState | null): void {
  if (state === null) activeStreamStates.delete(stream)
  else activeStreamStates.set(stream, state)
  const aggregate = connectionState()
  if (aggregate === lastAggregateState) return
  lastAggregateState = aggregate
  for (const listener of [...aggregateListeners]) listener(aggregate)
}

/** A stream that connects on its first `subscribe`. */
export function createReconnectingStream<Frame, Cursor = never>(
  definition: StreamDefinition<Frame, Cursor>,
): ReconnectingStream<Frame, Cursor> {
  const idleCloseMs = definition.idleCloseMs ?? 0
  const identity = {}
  const subscribers = new Set<StreamSubscriber<Frame>>()
  const stateListeners = new Set<(state: ConnectionState) => void>()

  let state: ConnectionState = "connecting"
  let cursor: Cursor | null = null
  let transport: StreamTransport | null = null
  // A link that is not this one belongs to a closed connection
  let currentLink: StreamLink<Frame, Cursor> | null = null
  let isOpen = false
  let lastHeardMs = 0
  // An older backend sends no heartbeat: its silence says nothing
  let hasHeartbeat = false
  let silenceTimer: ReturnType<typeof setTimeout> | undefined
  let isSuspected = false
  let hasDroppedSinceOpen = false
  let failedAttempts = 0
  let isPlatformOffline = false
  let reconnectTimer: ReturnType<typeof setTimeout> | undefined
  let idleTimer: ReturnType<typeof setTimeout> | undefined
  let stopNetworkSignals: (() => void) | null = null

  function setState(next: ConnectionState): void {
    if (subscribers.size > 0) reportStreamState(identity, next)
    if (next === state) return
    state = next
    for (const listener of [...stateListeners]) listener(next)
  }

  function disconnectedState(): ConnectionState {
    const isOffline = isPlatformOffline || failedAttempts >= MAX_FAILED_ATTEMPTS
    return isOffline ? "offline" : "reconnecting"
  }

  function isCursorAfter(candidate: Cursor): boolean {
    if (cursor === null || !definition.isAfter) return true
    return definition.isAfter(candidate, cursor)
  }

  function signalResync(): void {
    for (const subscriber of [...subscribers]) subscriber.onResync?.()
  }

  function closeTransport(): void {
    const closing = transport
    transport = null
    currentLink = null
    isOpen = false
    clearTimeout(silenceTimer)
    closing?.close()
  }

  function watchSilence(): void {
    clearTimeout(silenceTimer)
    const silentMs = Date.now() - lastHeardMs
    isSuspected = silentMs >= SUSPICIOUS_SILENCE_MS
    silenceTimer = isSuspected
      ? setTimeout(judgeSilence, LAST_CHANCE_MS, lastHeardMs)
      : setTimeout(watchSilence, SUSPICIOUS_SILENCE_MS - silentMs)
  }

  function judgeSilence(heardBeforeSuspicionMs: number): void {
    const isSilent = lastHeardMs === heardBeforeSuspicionMs
    const isLifeExpected = hasHeartbeat || !isOpen
    if (!isSilent || !isLifeExpected) return watchSilence()
    if (transport?.breakOff) transport.breakOff()
    else currentLink?.dropped()
  }

  function scheduleReconnect(): void {
    if (subscribers.size === 0 || reconnectTimer !== undefined) return
    reconnectTimer = setTimeout(connect, retryDelayMs(failedAttempts, definition.backoff))
  }

  function createLink(): StreamLink<Frame, Cursor> {
    const link: StreamLink<Frame, Cursor> = {
      opened() {
        if (link !== currentLink || isOpen) return
        isOpen = true
        lastHeardMs = Date.now()
        failedAttempts = 0
        isPlatformOffline = false
        const isResyncOwed = hasDroppedSinceOpen && cursor === null
        hasDroppedSinceOpen = false
        setState("open")
        if (isResyncOwed) signalResync()
      },
      heard(messageType) {
        if (link !== currentLink) return
        lastHeardMs = Date.now()
        if (messageType === HEARTBEAT_TYPE) hasHeartbeat = true
      },
      deliver(frame, frameCursor) {
        if (link !== currentLink) return
        if (frameCursor !== undefined) {
          if (!isCursorAfter(frameCursor)) return
          cursor = frameCursor
        }
        for (const subscriber of [...subscribers]) subscriber.onFrame(frame)
      },
      advance(nextCursor) {
        if (link !== currentLink || !isCursorAfter(nextCursor)) return
        cursor = nextCursor
      },
      resync() {
        if (link !== currentLink) return
        cursor = null
        signalResync()
      },
      dropped() {
        if (link !== currentLink) return
        if (isOpen) hasDroppedSinceOpen = true
        closeTransport()
        failedAttempts += 1
        setState(disconnectedState())
        scheduleReconnect()
      },
    }
    return link
  }

  function connect(): void {
    clearTimeout(reconnectTimer)
    reconnectTimer = undefined
    const link = createLink()
    currentLink = link
    lastHeardMs = Date.now()
    hasHeartbeat = false
    watchSilence()
    const opened = definition.connect(cursor, link)
    // The transport may have dropped while it was being opened
    if (currentLink === link) transport = opened
    else opened.close()
  }

  function onNetworkBack(): void {
    isPlatformOffline = false
    // The timer may have slept with the page
    if (transport && !isSuspected) watchSilence()
    if (isOpen) return setState("open")
    if (reconnectTimer === undefined) return
    setState(disconnectedState())
    connect()
  }

  function onNetworkLost(): void {
    isPlatformOffline = true
    setState("offline")
  }

  function listenToNetwork(): void {
    if (stopNetworkSignals) return
    const stopOnline = onOnline(onNetworkBack)
    const stopOffline = onOffline(onNetworkLost)
    // A tab back in the foreground retries at once: its hidden time may have grown the backoff
    const stopForeground = onForeground(onNetworkBack)
    stopNetworkSignals = () => {
      stopOnline()
      stopOffline()
      stopForeground()
    }
  }

  function closeIdle(): void {
    idleTimer = undefined
    if (subscribers.size > 0) return
    clearTimeout(reconnectTimer)
    reconnectTimer = undefined
    closeTransport()
    stopNetworkSignals?.()
    stopNetworkSignals = null
    failedAttempts = 0
    hasDroppedSinceOpen = false
    isPlatformOffline = false
    setState("connecting")
  }

  function subscribe(subscriber: StreamSubscriber<Frame>): () => void {
    subscribers.add(subscriber)
    clearTimeout(idleTimer)
    idleTimer = undefined
    if (subscribers.size === 1) reportStreamState(identity, state)
    listenToNetwork()
    if (!transport && reconnectTimer === undefined) connect()
    let isSubscribed = true
    return () => {
      if (!isSubscribed) return
      isSubscribed = false
      subscribers.delete(subscriber)
      if (subscribers.size > 0) return
      reportStreamState(identity, null)
      if (idleCloseMs > 0) idleTimer = setTimeout(closeIdle, idleCloseMs)
      else closeIdle()
    }
  }

  return {
    subscribe,
    cursor: () => cursor,
    state: () => state,
    subscribeState(listener) {
      stateListeners.add(listener)
      return () => {
        stateListeners.delete(listener)
      }
    },
  }
}
