// The change feed (SSE `/sync/stream`): every change to the user's documents and assets, resumed from the last applied `seq`.
// - Built on the shared stream core (`connection.ts`): backoff, resume, close on the last unsubscribe and connection state
// - A fresh page starts at the head the server announces (`cursor` event), so it replays nothing; `syncCursorReady` waits
//   for it and holds the feed open meanwhile
// - A first connection that fails or announces no head in time moves the cursor to 0: reads may then run before any head
//   is known, so the next connection replays everything
// - Never resyncs today: the server replays from any `seq`
import { getApiBase } from "../setup"
import { getDeviceId } from "../http/deviceId"
import { createReconnectingStream, type ConnectionStateSource, type StreamLink, type StreamTransport } from "./connection"

export interface ChangeEvent {
  seq: number
  resource_kind: "document" | "asset" | "vault_root"
  resource_key: string
  version: number | null
  /** What happened to the resource; a `delete` means it is gone, a `move` that its key changed. */
  operation: "write" | "move" | "delete"
  device_id: string | null
  /** On the vacated key of a renamed resource: the key it now lives under. */
  moved_to?: string | null
}

type Listener = (event: ChangeEvent) => void

// Startup reads wait at most this long for the head. Past it they run, and the next connection replays everything.
const CURSOR_TIMEOUT_MS = 5_000
const REPLAY_EVERYTHING_SEQ = 0

let cursorReady: Promise<void> | null = null
let markCursorReady = () => {}
// The subscription that keeps the feed open until the head is known.
let releaseCursorHold: (() => void) | null = null

function releaseCursor(): void {
  markCursorReady()
  const release = releaseCursorHold
  releaseCursorHold = null
  release?.()
}

function parseData<T>(message: Event): T | null {
  try {
    return JSON.parse((message as MessageEvent<string>).data) as T
  } catch {
    return null
  }
}

function openChangeFeed(seq: number | null, link: StreamLink<ChangeEvent, number>): StreamTransport {
  const source = new EventSource(`${getApiBase()}/sync/stream${seq === null ? "" : `?since=${seq}`}`)

  const drop = () => {
    clearTimeout(headTimer)
    link.advance(REPLAY_EVERYTHING_SEQ)
    releaseCursor()
    link.dropped()
  }
  const headTimer = seq === null ? setTimeout(drop, CURSOR_TIMEOUT_MS) : undefined

  // Any event means the server subscribed first, so reads from here on miss nothing.
  const startFromHere = () => {
    clearTimeout(headTimer)
    link.opened()
    releaseCursor()
  }

  source.onopen = () => link.opened()
  source.addEventListener("cursor", (message) => {
    const head = parseData<{ seq: number }>(message)
    if (!head) return
    // Only a fresh page starts at the head; a resumed one still owes the replay up to it.
    if (changeFeed.cursor() === null) link.advance(head.seq)
    startFromHere()
  })
  source.addEventListener("change", (message) => {
    const event = parseData<ChangeEvent>(message)
    if (!event) return
    // A server without the head event replays instead: its first change is where reads start.
    link.deliver(event, event.seq)
    startFromHere()
  })
  source.onerror = drop

  return {
    close() {
      clearTimeout(headTimer)
      source.close()
    },
  }
}

const changeFeed = createReconnectingStream<ChangeEvent, number>({
  connect: openChangeFeed,
  isAfter: (seq, previous) => seq > previous,
})

/** The change feed's connection state. */
export const changeFeedConnection: ConnectionStateSource = changeFeed

function isEventSourceAvailable(): boolean {
  return typeof EventSource !== "undefined"
}

/**
 * Resolve once the change feed knows the head it starts from, opening the feed if needed.
 *
 * - Await it before reading state that change events refresh: every change after the read then arrives as an event
 * - Resolves at once without EventSource (tests, server rendering), and after a failed or slow first connection
 */
export function syncCursorReady(): Promise<void> {
  if (cursorReady) return cursorReady
  cursorReady = new Promise((resolve) => { markCursorReady = resolve })
  if (!isEventSourceAvailable() || changeFeed.cursor() !== null) markCursorReady()
  else releaseCursorHold = changeFeed.subscribe({ onFrame: () => {} })
  return cursorReady
}

/** Subscribe to this user's change feed, to other devices' changes only unless `ownDevice`. Returns an unsubscribe function. */
export function subscribeToChanges(listener: Listener, { ownDevice = false }: { ownDevice?: boolean } = {}): () => void {
  void syncCursorReady()
  if (!isEventSourceAvailable()) return () => {}
  return changeFeed.subscribe({
    onFrame(event) {
      // A device's own write reaches only the listeners that asked for it, the others already hold that state.
      const isOwnChange = Boolean(event.device_id) && event.device_id === getDeviceId()
      if (ownDevice || !isOwnChange) listener(event)
    },
  })
}
