// Follows files, folders and git checkouts on the host's disk that open views show. Changed files are announced as file
// events, a changed checkout to those who watch it.
import { announceFileChange } from "../state/fileEvents"
import { fileWatchUrl } from "../urls"
import { createReconnectingStream, type ConnectionStateSource, type StreamLink, type StreamTransport } from "./connection"
import { openWebSocket } from "./transports"

/** Absolute paths; a folder covers every file below it. */
export interface WatchTargets {
  files: readonly string[]
  folders: readonly string[]
}

/** Registrations within this time go out as one frame. */
const SET_DEBOUNCE_MS = 50

// How many registrations hold each path
const fileHolders = new Map<string, number>()
const folderHolders = new Map<string, number>()

/** What a registration hears of its checkouts beside a change of their git state. */
interface CheckoutListeners {
  /** A file that already counts as changed was saved again. */
  onSaved?: (path: string) => void
  /** Nothing will be reported of this checkout: its reader has to ask by itself. Told at once to a listener that joins later. */
  onUnwatched?: (path: string) => void
}

interface CheckoutRegistration extends CheckoutListeners {
  onChange: (path: string) => void
}

const checkoutRegistrations = new Map<string, Set<CheckoutRegistration>>()
// The server names a checkout it does not watch once per connection: kept for listeners that join later
const unwatchedCheckouts = new Set<string>()

let openSocket: WebSocket | null = null
let sentFrame: string | null = null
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
  const checkouts = [...checkoutRegistrations.keys()].sort()
  const frame = JSON.stringify({
    type: "watch", files: [...fileHolders.keys()].sort(), folders: [...folderHolders.keys()].sort(), ...(checkouts.length > 0 && { checkouts }),
  })
  if (frame === sentFrame) return
  current.send(frame)
  sentFrame = frame
  // A checkout that left the set is looked at anew when it returns
  for (const path of unwatchedCheckouts) if (!checkoutRegistrations.has(path)) unwatchedCheckouts.delete(path)
}

function announceCheckout(path: string, listener: keyof CheckoutRegistration = "onChange"): void {
  for (const registration of checkoutRegistrations.get(path) ?? []) registration[listener]?.(path)
}

/** Report every watched path once, a folder by its own path. */
function announceWatched(): void {
  for (const path of checkoutRegistrations.keys()) announceCheckout(path)
  for (const path of [...fileHolders.keys(), ...folderHolders.keys()]) announceFileChange(path)
}

const REPORT_TYPES = ["changed", "checkout_changed", "checkout_saved", "checkout_unwatched"] as const

interface ReportFrame {
  type: (typeof REPORT_TYPES)[number]
  path: string
}

function parseReport(data: unknown): ReportFrame | null {
  if (typeof data !== "string") return null
  try {
    const frame = JSON.parse(data) as { type?: unknown; path?: unknown }
    const type = REPORT_TYPES.find((known) => known === frame.type)
    return type && typeof frame.path === "string" ? { type, path: frame.path } : null
  } catch {
    return null
  }
}

function forgetSocket(socket: WebSocket): void {
  if (openSocket !== socket) return
  openSocket = null
  sentFrame = null
  unwatchedCheckouts.clear()
}

function openWatchSocket(_cursor: null, link: StreamLink<ReportFrame, never>): StreamTransport {
  const socket = openWebSocket(fileWatchUrl(), (data) => {
    const frame = parseReport(data)
    if (frame !== null) link.deliver(frame)
  })
  socket.onopen = () => {
    openSocket = socket
    // Before `opened`, whose resync starts readers: the server then watches again before they read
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

const fileWatchStream = createReconnectingStream<ReportFrame>({ connect: openWatchSocket })

export const fileWatchConnection: ConnectionStateSource = fileWatchStream

function announce({ type, path }: ReportFrame): void {
  switch (type) {
    case "changed": return announceFileChange(path)
    case "checkout_changed": return announceCheckout(path)
    case "checkout_saved": return announceCheckout(path, "onSaved")
    case "checkout_unwatched":
      unwatchedCheckouts.add(path)
      return announceCheckout(path, "onUnwatched")
  }
}

function flush(): void {
  const isWatchingAnything = fileHolders.size > 0 || folderHolders.size > 0 || checkoutRegistrations.size > 0
  if (!isWatchingAnything) {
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
 * Announce disk changes of files and folders to the `onFileChange` listeners until the returned function is called. A
 * change in a folder names the changed file. After a reconnect every watched path is announced once, a folder by its own.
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
 * Call `onChange` with its path whenever the git state of a checkout in `checkouts` (absolute folders) changes: its changed
 * files, commit or branches. Also once per checkout when its watch starts and after a reconnect. A folder outside a git
 * repository is never reported. Returns the unwatch.
 */
export function watchCheckouts(checkouts: readonly string[], onChange: (path: string) => void, listeners: CheckoutListeners = {}): () => void {
  const registration: CheckoutRegistration = { ...listeners, onChange }
  for (const path of checkouts) {
    checkoutRegistrations.set(path, (checkoutRegistrations.get(path) ?? new Set()).add(registration))
    if (unwatchedCheckouts.has(path)) registration.onUnwatched?.(path)
  }
  scheduleFlush()
  return () => {
    for (const path of checkouts) {
      const registrations = checkoutRegistrations.get(path)
      registrations?.delete(registration)
      if (registrations?.size === 0) checkoutRegistrations.delete(path)
    }
    scheduleFlush()
  }
}
