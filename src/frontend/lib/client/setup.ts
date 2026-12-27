// What the data layer needs from the platform it runs on (contract client-data-layer, "Setup"): the app installs one
// `ClientPlatform` through `configureClient` before its first request; the browser and desktop one is `lib/clientSetup.ts`.
// - A request or stream before `configureClient` throws, naming the missing setup
// - Kept on `globalThis` under a symbol: a module reloaded on its own (hot reload, `vi.resetModules`) still finds it
// - Every optional field has a working default without it: timers instead of display frames, no signal otherwise

/** Persistent key-value storage (device id, read marks); best effort, never throws. */
export interface ClientStorage {
  get(key: string): string | null
  set(key: string, value: string): void
  remove(key: string): void
}

export interface ClientPlatform {
  /** The backend's API base (`<origin>/api`), read at call time: the desktop app's chosen server can change. */
  apiBase(): string
  /** The origin the app's own pages are served from (share links). */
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
  /** Called with every message received over a WebSocket, an EventSource or a streamed reply of the layer; `type`: the event's name where the transport has one. */
  onStreamMessage?(data: string | ArrayBuffer, type?: string): void
}

const PLATFORM_KEY = Symbol.for("gigachad.clientPlatform")
/** Delay of a frame when the platform schedules none. */
const FALLBACK_FRAME_MS = 50

type PlatformHolder = { [PLATFORM_KEY]?: ClientPlatform }

/** Install the platform every request and stream of the layer uses; call once, before the first request. */
export function configureClient(platform: ClientPlatform): void {
  (globalThis as PlatformHolder)[PLATFORM_KEY] = platform
}

/** The installed platform; throws before `configureClient`. */
export function clientPlatform(): ClientPlatform {
  const platform = (globalThis as PlatformHolder)[PLATFORM_KEY]
  if (!platform) throw new Error("The data layer is not set up: call configureClient(platform) before the first request")
  return platform
}

export function getApiBase(): string {
  return clientPlatform().apiBase()
}

/** Tell the platform about a message received over one of the layer's streams. */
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

/** Whether the app is out of sight; never when the platform cannot tell. */
export function isHidden(): boolean {
  return clientPlatform().isHidden?.() ?? false
}

/** `listener` on every write to `storage` by another app instance; a no-op stop when the platform reports none. */
export function onStorageChange(listener: (key: string | null) => void): () => void {
  return clientPlatform().onStorageChange?.(listener) ?? NO_SIGNAL
}
