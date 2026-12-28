// What the data layer needs from the platform it runs on. The app installs one `ClientPlatform` through `configureClient`
// before its first request; a request or stream before that throws.

/** Persistent key-value storage; best effort, never throws. */
export interface ClientStorage {
  get(key: string): string | null
  set(key: string, value: string): void
  remove(key: string): void
}

export interface ClientPlatform {
  /** The backend's API base (`<origin>/api`), read at call time: the desktop app's chosen server can change. */
  apiBase(): string
  /** The origin the app's own pages are served from. */
  appOrigin(): string
  storage: ClientStorage
  /** Run `callback` at the next display frame; returns the cancel, or undefined when no frame comes (hidden page). */
  scheduleFrame?(callback: () => void): (() => void) | undefined
  /** Call `listener` whenever the network comes back; returns the stop. */
  onOnline?(listener: () => void): () => void
  /** Call `listener` whenever the network is lost; returns the stop. */
  onOffline?(listener: () => void): () => void
  /** Call `listener` whenever the app returns to the foreground; returns the stop. */
  onForeground?(listener: () => void): () => void
  /** Whether nobody can see the app now (hidden page); `onForeground` reports its return. */
  isHidden?(): boolean
  /** Call `listener` with the key another instance of the app (a browser tab) wrote to `storage`; returns the stop. */
  onStorageChange?(listener: (key: string | null) => void): () => void
  /** Headers that mark a request for the performance records. */
  requestHeaders?(): Record<string, string>
  /** Called with every message of a WebSocket, an EventSource or a streamed reply; `type`: the event's name where it has one. */
  onStreamMessage?(data: string | ArrayBuffer, type?: string): void
}

// On `globalThis`: a module reloaded on its own (hot reload, `vi.resetModules`) still finds the platform
const PLATFORM_KEY = Symbol.for("gigachad.clientPlatform")
const FALLBACK_FRAME_MS = 50

type PlatformHolder = { [PLATFORM_KEY]?: ClientPlatform }

export function configureClient(platform: ClientPlatform): void {
  (globalThis as PlatformHolder)[PLATFORM_KEY] = platform
}

export function clientPlatform(): ClientPlatform {
  const platform = (globalThis as PlatformHolder)[PLATFORM_KEY]
  if (!platform) throw new Error("The data layer is not set up: call configureClient(platform) before the first request")
  return platform
}

export function getApiBase(): string {
  return clientPlatform().apiBase()
}

export function reportStreamMessage(data: string | ArrayBuffer, type?: string): void {
  clientPlatform().onStreamMessage?.(data, type)
}

/** Run `callback` at the next display frame, or after a short timer when the platform has none. Returns the cancel. */
export function scheduleFrame(callback: () => void): () => void {
  const cancelFrame = clientPlatform().scheduleFrame?.(callback)
  if (cancelFrame) return cancelFrame
  const timer = setTimeout(callback, FALLBACK_FRAME_MS)
  return () => clearTimeout(timer)
}

const NO_SIGNAL = () => {}

/** `listener` on every network return; a no-op stop when the platform reports none. */
export function onOnline(listener: () => void): () => void {
  return clientPlatform().onOnline?.(listener) ?? NO_SIGNAL
}

/** `listener` on every network loss; a no-op stop when the platform reports none. */
export function onOffline(listener: () => void): () => void {
  return clientPlatform().onOffline?.(listener) ?? NO_SIGNAL
}

/** `listener` on every return to the foreground; a no-op stop when the platform reports none. */
export function onForeground(listener: () => void): () => void {
  return clientPlatform().onForeground?.(listener) ?? NO_SIGNAL
}

/** Whether the app is out of sight; false when the platform cannot tell. */
export function isHidden(): boolean {
  return clientPlatform().isHidden?.() ?? false
}

/** `listener` on every write to `storage` by another app instance; a no-op stop when the platform reports none. */
export function onStorageChange(listener: (key: string | null) => void): () => void {
  return clientPlatform().onStorageChange?.(listener) ?? NO_SIGNAL
}
