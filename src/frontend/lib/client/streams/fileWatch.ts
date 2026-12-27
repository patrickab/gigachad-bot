// The file watch socket (`WS /api/files/watch`): disk files the open views follow, announced through `state/fileEvents.ts`,
// and git checkouts whose state they show (`watchCheckouts`), told to their own listeners only.
// - Built on the shared stream core (`connection.ts`): backoff, connection state, close when nothing is watched
// - Cursorless: every reopen after a drop sends the watch set again, then resyncs by announcing every watched path once;
//   the first open does not
import { announceFileChange } from "../state/fileEvents"
import { fileWatchUrl } from "../urls"
import { createReconnectingStream, type ConnectionStateSource, type StreamLink, type StreamTransport } from "./connection"
import { openWebSocket } from "./transports"

/** What one registration watches: absolute files and folders, a folder covers every file below it. */
export interface WatchTargets {
  files: readonly string[]
  folders: readonly string[]
}

// Registrations arriving within this window go out as one `watch` frame.
const SET_DEBOUNCE_MS = 50

// How many registrations hold each path. A path is watched while it has a holder.
const fileHolders = new Map<string, number>()
const folderHolders = new Map<string, number>()

/** Who hears of each watched checkout. */
const checkoutListeners = new Map<string, Set<(path: string) => void>>()

// The open socket, null while connecting or disconnected.
let openSocket: WebSocket | null = null
// The last `watch` frame the open socket was sent, so an unchanged set sends nothing.
let sentFrame: string | null = null
// The subscription that holds the stream open while anything is watched.
let releaseStream: (() => void) | null = null
let flushTimer: ReturnType<typeof setTimeout> | undefined

function hold(holders: Map<string, number>, paths: Iterable<string>): void {
  for (const path of paths) holders.set(path, (holders.get(path) ?? 0) + 1)
}

function drop(holders: Map<string, number>, paths: Iterable<string>): void {
  for (const path of paths) {
    const remaining = (holders.get(path) ?? 0) - 1
    if (remaining > 0) holders.set(path, remaining)
    else holders.delete(path)
  }
}

function sendSet(current: WebSocket): void {
  const checkouts = [...checkoutListeners.keys()].sort()
  const frame = JSON.stringify({
    type: "watch", files: [...fileHolders.keys()].sort(), folders: [...folderHolders.keys()].sort(), ...(checkouts.length > 0 && { checkouts }),
  })
  if (frame === sentFrame) return
  current.send(frame)
  sentFrame = frame
}

function announceCheckout(path: string): void {
  for (const listener of checkoutListeners.get(path) ?? []) listener(path)
}

/** Report every watched path once: files by their own path, folders by the folder path (something below may have changed). */
function announceWatched(): void {
  for (const path of checkoutListeners.keys()) announceCheckout(path)
  for (const path of [...fileHolders.keys(), ...folderHolders.keys()]) announceFileChange(path)
}

interface ChangedFrame {
  type: "changed" | "checkout_changed"
  path: string
}

function parseChanged(data: unknown): ChangedFrame | null {
  if (typeof data !== "string") return null
  try {
    const { type, path } = JSON.parse(data) as { type?: unknown; path?: unknown }
    return (type === "changed" || type === "checkout_changed") && typeof path === "string" ? { type, path } : null
  } catch {
    return null
  }
}

function forgetSocket(socket: WebSocket): void {
  if (openSocket !== socket) return
  openSocket = null
  sentFrame = null
}

function openWatchSocket(_cursor: null, link: StreamLink<ChangedFrame, never>): StreamTransport {
  const socket = openWebSocket(fileWatchUrl(), (data) => {
    const frame = parseChanged(data)
    if (frame !== null) link.deliver(frame)
  })
  socket.onopen = () => {
    openSocket = socket
    // The frame goes before `opened`, whose resync starts readers: they then run after the server watches again.
    sendSet(socket)
    link.opened()
  }
  socket.onclose = () => {
    forgetSocket(socket)
    link.dropped()
  }
  return {
    close() {
      socket.onclose = null
      forgetSocket(socket)
      socket.close()
    },
  }
}

const fileWatchStream = createReconnectingStream<ChangedFrame>({ connect: openWatchSocket })

/** The file watch socket's connection state. */
export const fileWatchConnection: ConnectionStateSource = fileWatchStream

function announce({ type, path }: ChangedFrame): void {
  if (type === "checkout_changed") announceCheckout(path)
  else announceFileChange(path)
}

function flush(): void {
  const isWatchingAnything = fileHolders.size > 0 || folderHolders.size > 0 || checkoutListeners.size > 0
  if (!isWatchingAnything) {
    // Closing the socket drops the server's watch set too.
    releaseStream?.()
    releaseStream = null
  } else if (!releaseStream) {
    releaseStream = fileWatchStream.subscribe({ onFrame: announce, onResync: announceWatched })
  } else if (openSocket) {
    sendSet(openSocket)
  }
}

function scheduleFlush(): void {
  clearTimeout(flushTimer)
  flushTimer = setTimeout(flush, SET_DEBOUNCE_MS)
}

/**
 * Follow the disk changes of absolute files and folders until the returned function is called.
 *
 * - One lazy WebSocket per browser tab serves every registration. It opens on the first and closes after the last leaves
 * - A path held by several registrations is sent once and unwatched only when the last one leaves
 * - Each change goes to the `onFileChange` listeners, a folder watch reports the changed file inside it
 * - After a reconnect every watched path is reported once more, since writes during the outage were missed; not on the first open
 */
export function watchFiles({ files, folders }: WatchTargets): () => void {
  const watchedFiles = new Set(files)
  const watchedFolders = new Set(folders)
  hold(fileHolders, watchedFiles)
  hold(folderHolders, watchedFolders)
  scheduleFlush()
  let released = false
  return () => {
    if (released) return
    released = true
    drop(fileHolders, watchedFiles)
    drop(folderHolders, watchedFolders)
    scheduleFlush()
  }
}

/**
 * Call `onChange` with its path whenever the git state of a checkout in `checkouts` (absolute folders) changes: its changed files, commit or branches.
 *
 * - Also called once per checkout when its watch runs and after a reconnect, since nobody saw the changes before
 * - A folder outside a git repository is never reported
 */
export function watchCheckouts(checkouts: readonly string[], onChange: (path: string) => void): () => void {
  // An own function per registration, so one leaving never takes another's
  const listener = (path: string) => onChange(path)
  for (const path of checkouts) checkoutListeners.set(path, (checkoutListeners.get(path) ?? new Set()).add(listener))
  scheduleFlush()
  return () => {
    for (const path of checkouts) {
      const listeners = checkoutListeners.get(path)
      listeners?.delete(listener)
      if (listeners?.size === 0) checkoutListeners.delete(path)
    }
    scheduleFlush()
  }
}
