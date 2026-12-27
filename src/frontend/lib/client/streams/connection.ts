// The shared core of every stream client (contract client-data-layer, "Streams" and "Connection state"): reconnect with
// capped backoff, resume from the last delivered cursor, one explicit `resync`, close on the last unsubscribe, and the
// connection state per stream and as one aggregate.
// - A stream adds only its transport: `connect(cursor, link)` opens one connection and reports through `link`
// - That connection is opened through `transports.ts`, which counts its messages for the performance records
// - Calls from the link of a closed connection are ignored, so a late event of an old transport never leaks through
// - Frames whose cursor is not after the delivered one are dropped (needs `isAfter`), so a replay delivers nothing twice
// - A reopen after a drop with no cursor (cursorless stream, or one forgotten by `resync`) signals `resync` once
// - Online/offline and foreground come from the platform (`setup.ts`); the core touches no DOM global
import { onForeground, onOffline, onOnline } from "../setup"

export type ConnectionState = "connecting" | "open" | "reconnecting" | "offline"

/** Consecutive failed attempts after which a stream reads `offline`, one bound for every stream. */
export const MAX_FAILED_ATTEMPTS = 3
// A backend restart (deploy, dev reload) is back within seconds: a longer wait only delays the page's recovery.
const DEFAULT_BACKOFF = { initialMs: 500, maxMs: 3_000 }
const STATE_SEVERITY: Record<ConnectionState, number> = { open: 0, connecting: 1, reconnecting: 2, offline: 3 }

/** How a transport reports one connection to the core. */
export interface StreamLink<Frame, Cursor> {
  /** The connection is up: state `open`, backoff reset. Repeated calls do nothing. */
  opened(): void
  /** Hand `frame` to every subscriber, unless its `cursor` is not after the last delivered one. */
  deliver(frame: Frame, cursor?: Cursor): void
  /** Move the cursor without a frame (a head the server announces); never moves it back. */
  advance(cursor: Cursor): void
  /** The server cannot replay from the cursor: forget it and signal `resync` to every subscriber. */
  resync(): void
  /** The connection broke: the core closes it and reconnects with backoff while anyone subscribes. */
  dropped(): void
}

export interface StreamTransport {
  close(): void
}

export interface StreamDefinition<Frame, Cursor> {
  /** Open one connection that resumes after `cursor` (null: none known yet, or a cursorless stream). */
  connect(cursor: Cursor | null, link: StreamLink<Frame, Cursor>): StreamTransport
  /** Whether `cursor` comes after `previous`; without it cursors are opaque and every frame is delivered. */
  isAfter?(cursor: Cursor, previous: Cursor): boolean
  /** Delay before the first retry, doubled per failed attempt up to `maxMs`; default 0.5 s to 3 s. */
  backoff?: { initialMs: number; maxMs: number }
  /** Keep the connection this long after the last unsubscribe, so a remount reuses it; default 0. */
  idleCloseMs?: number
}

export interface StreamSubscriber<Frame> {
  onFrame(frame: Frame): void
  /** Frames were missed and cannot be replayed: re-read state. */
  onResync?(): void
}

/** A connection state, readable now and subscribable. */
export interface ConnectionStateSource {
  state(): ConnectionState
  subscribeState(listener: (state: ConnectionState) => void): () => void
}

export interface ReconnectingStream<Frame, Cursor> extends ConnectionStateSource {
  /** Receive frames from now on, opening the connection if needed. Returns the unsubscribe. */
  subscribe(subscriber: StreamSubscriber<Frame>): () => void
  /** The last delivered or advanced cursor, null when none is known. */
  cursor(): Cursor | null
}

// The state of every stream that has subscribers; the aggregate is the worst of them.
const activeStreamStates = new Map<object, ConnectionState>()
const aggregateListeners = new Set<(state: ConnectionState) => void>()
let lastAggregateState: ConnectionState = "open"

/** The worst state among streams with subscribers, `open` when none has any. */
export function connectionState(): ConnectionState {
  let worst: ConnectionState = "open"
  for (const state of activeStreamStates.values()) if (STATE_SEVERITY[state] > STATE_SEVERITY[worst]) worst = state
  return worst
}

/** Call `listener` whenever the aggregate `connectionState()` changes. Returns the unsubscribe. */
export function subscribeConnectionState(listener: (state: ConnectionState) => void): () => void {
  aggregateListeners.add(listener)
  return () => {
    aggregateListeners.delete(listener)
  }
}

/** Record a stream's state for the aggregate, or remove it with null. */
function reportStreamState(stream: object, state: ConnectionState | null): void {
  if (state === null) activeStreamStates.delete(stream)
  else activeStreamStates.set(stream, state)
  const aggregate = connectionState()
  if (aggregate === lastAggregateState) return
  lastAggregateState = aggregate
  for (const listener of [...aggregateListeners]) listener(aggregate)
}

/** Build one stream client on the shared core; nothing connects before the first `subscribe`. */
export function createReconnectingStream<Frame, Cursor = never>(
  definition: StreamDefinition<Frame, Cursor>,
): ReconnectingStream<Frame, Cursor> {
  const { initialMs, maxMs } = definition.backoff ?? DEFAULT_BACKOFF
  const idleCloseMs = definition.idleCloseMs ?? 0
  const identity = {}
  const subscribers = new Set<StreamSubscriber<Frame>>()
  const stateListeners = new Set<(state: ConnectionState) => void>()

  let state: ConnectionState = "connecting"
  let cursor: Cursor | null = null
  let transport: StreamTransport | null = null
  // The link of the current connection; a link that is not this one belongs to a closed connection.
  let currentLink: StreamLink<Frame, Cursor> | null = null
  let isOpen = false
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
    closing?.close()
  }

  function scheduleReconnect(): void {
    if (subscribers.size === 0 || reconnectTimer !== undefined) return
    const delayMs = Math.min(initialMs * 2 ** (failedAttempts - 1), maxMs)
    reconnectTimer = setTimeout(connect, delayMs)
  }

  function createLink(): StreamLink<Frame, Cursor> {
    const link: StreamLink<Frame, Cursor> = {
      opened() {
        if (link !== currentLink || isOpen) return
        isOpen = true
        failedAttempts = 0
        isPlatformOffline = false
        const isResyncOwed = hasDroppedSinceOpen && cursor === null
        hasDroppedSinceOpen = false
        setState("open")
        if (isResyncOwed) signalResync()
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
    const opened = definition.connect(cursor, link)
    // The transport may have dropped while it was being opened.
    if (currentLink === link) transport = opened
    else opened.close()
  }

  function onNetworkBack(): void {
    isPlatformOffline = false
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
    // A tab back in the foreground retries at once instead of waiting out a backoff its hidden time may have grown.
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
