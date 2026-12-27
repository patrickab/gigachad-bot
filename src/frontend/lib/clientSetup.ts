// The browser and desktop app's `ClientPlatform` for the data layer `@/lib/client` (contract client-data-layer, "Setup"):
// every page that talks to the backend installs it with `configureClient(browserClientPlatform)` before its first request.
// - API base, desktop app (contract desktop-app): the server origin the user chose through `@/lib/platform`, plus `/api`;
//   it throws before one is chosen, the app entry shows the server-address prompt instead of making requests
// - API base, browser: `NEXT_PUBLIC_API_BASE` when set at build, else the page's `/api`, or the local dev backend on a
//   loopback page
// - Importing `@/lib/platform` here installs its external-link handler in the app, whichever views are mounted
// - `app/layout.tsx` mirrors the API base rules in an inline script that loads the theme stylesheet before hydration
// - Requests are marked and stream messages counted for the performance records by `lib/perf`, once a page called
//   `startPageRecording`
// - Storage is `lib/storage`'s best-effort `localStorage`; signals are window events, added only while listened to
import type { ClientPlatform } from "@/lib/client"
import { requestHeaders } from "@/lib/perf/requestHeaders"
import { countStreamMessage } from "@/lib/perf/streamMessages"
import { platform } from "@/lib/platform"
import { readStorage, removeStorage, writeStorage } from "@/lib/storage"

/** Page hostnames on which the browser talks to the local dev backend directly. */
export const LOOPBACK_HOSTNAMES = ["localhost", "127.0.0.1"]
// SAFETY: next.config.mjs sets it for every build and dev server, vitest.config.ts for the tests
export const LOCAL_BACKEND_API_BASE = process.env.LOCAL_BACKEND_API_BASE as string

/**
 * `NEXT_PUBLIC_API_BASE` as an absolute URL.
 *
 * - A path (`/preview-api/8100/api`, factory previews) resolves against the page's origin: only the browser knows the
 *   origin the preview gate is reached at
 * - The server render has no page, it only needs a parseable URL
 */
function resolveApiBase(base: string): string {
  if (!base.startsWith("/")) return base
  return `${typeof window === "undefined" ? "http://127.0.0.1" : window.location.origin}${base}`
}

// Without a configured base: the local dev backend, or the page's own `/api` when the dev stack is reached over the
// tailnet, where Tailscale Serve routes `/api` to it.
const devBase = typeof window !== "undefined" && !LOOPBACK_HOSTNAMES.includes(window.location.hostname)
  ? "/api"
  : LOCAL_BACKEND_API_BASE
const browserApiBase = resolveApiBase(process.env.NEXT_PUBLIC_API_BASE || devBase)

function apiBase(): string {
  if (platform.kind === "browser") return browserApiBase
  const serverOrigin = platform.serverOrigin()
  if (!serverOrigin) throw new Error("No server address chosen yet: the desktop app asks for one before it reaches a backend")
  return `${serverOrigin}/api`
}

/** The next animation frame while the page is visible; none while hidden, where `requestAnimationFrame` stalls. */
function scheduleFrame(callback: () => void): (() => void) | undefined {
  const isFrameComing = typeof document !== "undefined" && !document.hidden && typeof requestAnimationFrame === "function"
  if (!isFrameComing) return undefined
  const frame = requestAnimationFrame(callback)
  return () => cancelAnimationFrame(frame)
}

function onOnline(listener: () => void): () => void {
  window.addEventListener("online", listener)
  return () => window.removeEventListener("online", listener)
}

function onOffline(listener: () => void): () => void {
  window.addEventListener("offline", listener)
  return () => window.removeEventListener("offline", listener)
}

/** Window focus, or the page becoming visible. */
function onForeground(listener: () => void): () => void {
  const listenWhenVisible = () => {
    if (document.visibilityState === "visible") listener()
  }
  window.addEventListener("focus", listener)
  document.addEventListener("visibilitychange", listenWhenVisible)
  return () => {
    window.removeEventListener("focus", listener)
    document.removeEventListener("visibilitychange", listenWhenVisible)
  }
}

function onStorageChange(listener: (key: string | null) => void): () => void {
  const deliver = (event: StorageEvent) => listener(event.key)
  window.addEventListener("storage", deliver)
  return () => window.removeEventListener("storage", deliver)
}

export const browserClientPlatform: ClientPlatform = {
  apiBase,
  appOrigin: () => window.location.origin,
  storage: { get: readStorage, set: writeStorage, remove: removeStorage },
  scheduleFrame,
  onOnline,
  onOffline,
  onForeground,
  isHidden: () => document.hidden,
  onStorageChange,
  requestHeaders,
  onStreamMessage: countStreamMessage,
}
