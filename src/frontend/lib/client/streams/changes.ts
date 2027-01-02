// The change feed: every change to the user's documents, assets, mounts and settings as an event, on this and on other devices. Each loaded
// page is a device of its own.
import { getApiBase } from "../setup"
import { getDeviceId } from "../http/deviceId"
import { createReconnectingStream, type StreamLink, type StreamTransport } from "./connection"
import { openEventSource, parseMessage } from "./transports"

export interface ChangeEvent {
  seq: number
  resource_kind: "document" | "asset" | "vault_root" | "setting"
  resource_key: string
  version: number | null
  operation: "write" | "move" | "delete"
  device_id: string | null
  /** On the vacated key of a renamed resource: the key it now lives under. */
  moved_to?: string | null
}

type Listener = (event: ChangeEvent) => void

/** How long startup reads wait for the head, the newest `seq` of the server. */
const CURSOR_TIMEOUT_MS = 5_000
const REPLAY_EVERYTHING_SEQ = 0

let cursorReady: Promise<void> | null = null
let markCursorReady = () => {}
// Ends the subscription that keeps the feed open until the head is known
let releaseCursorHold: (() => void) | null = null

function releaseCursor(): void {
  markCursorReady()
  const release = releaseCursorHold
  releaseCursorHold = null
  release?.()
}

function parseData<T>(message: Event): T | null {
  return parseMessage<T>((message as MessageEvent<string>).data)
}

function openChangeFeed(seq: number | null, link: StreamLink<ChangeEvent, number>): StreamTransport {
  const onDropped = () => {
    clearTimeout(headTimer)
    // Without a head the waiting reads run now: the next connection replays whatever they miss
    link.advance(REPLAY_EVERYTHING_SEQ)
    releaseCursor()
    link.dropped()
  }
  const headTimer = seq === null ? setTimeout(() => feed.breakOff(), CURSOR_TIMEOUT_MS) : undefined

  // Any event means that the server has subscribed, so reads from here on miss nothing
  const startFromHere = () => {
    clearTimeout(headTimer)
    link.opened()
    releaseCursor()
  }

  const feed = openEventSource(`${getApiBase()}/sync/stream${seq === null ? "" : `?since=${seq}`}`, link, {
    cursor(message) {
      const head = parseData<{ seq: number }>(message)
      if (!head) return
      // Only a fresh page starts at the head: a resumed one still gets the replay up to it
      if (changeFeed.cursor() === null) link.advance(head.seq)
      startFromHere()
    },
    change(message) {
      const event = parseData<ChangeEvent>(message)
      if (!event) return
      // An older server announces no head and replays instead
      link.deliver(event, event.seq)
      startFromHere()
    },
  }, onDropped)

  return {
    ...feed,
    close() {
      clearTimeout(headTimer)
      feed.close()
    },
  }
}

const changeFeed = createReconnectingStream<ChangeEvent, number>({
  connect: openChangeFeed,
  isAfter: (seq, previous) => seq > previous,
})

function isEventSourceAvailable(): boolean {
  return typeof EventSource !== "undefined"
}

/**
 * Resolves once the change feed delivers every later change. Await it before reading state that change events refresh, or
 * a change made during the read is missed. It never rejects, and resolves after a few seconds also without a connection.
 */
export function syncCursorReady(): Promise<void> {
  if (cursorReady) return cursorReady
  cursorReady = new Promise((resolve) => { markCursorReady = resolve })
  if (!isEventSourceAvailable() || changeFeed.cursor() !== null) markCursorReady()
  else releaseCursorHold = changeFeed.subscribe({ onFrame: () => {} })
  return cursorReady
}

/** Hear of the changes other devices make, with `ownDevice` also of this device's own. Returns the unsubscribe. */
export function subscribeToChanges(listener: Listener, { ownDevice = false }: { ownDevice?: boolean } = {}): () => void {
  void syncCursorReady()
  if (!isEventSourceAvailable()) return () => {}
  return changeFeed.subscribe({
    onFrame(event) {
      const isOwnChange = Boolean(event.device_id) && event.device_id === getDeviceId()
      if (ownDevice || !isOwnChange) listener(event)
    },
  })
}
