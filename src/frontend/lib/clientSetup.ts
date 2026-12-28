// Connects the data layer `@/lib/client` to the browser or desktop app: every page that talks to the backend passes
// `browserClientPlatform` to `configureClient` before its first request.
// Also the page's inline script for the backend's theme stylesheet, which reaches the backend at the same address.
import type { ClientPlatform } from "@/lib/client"
import { requestHeaders } from "@/lib/perf/requestHeaders"
import { countStreamMessage } from "@/lib/perf/streamMessages"
// Every page with a backend loads this file, and with it the desktop app's handler for external links
import "@/lib/platform"
import { injectedSettings, type DesktopSettings } from "@/lib/platform/desktop"
import { readStorage, removeStorage, writeStorage } from "@/lib/storage"

const API_ADDRESSES = {
  /** Absolute, or a path on the page's origin as in factory previews. */
  configured: process.env.NEXT_PUBLIC_API_BASE || "",
  // SAFETY: next.config.mjs sets it for every build and dev server, vitest.config.ts for the tests
  localBackend: process.env.LOCAL_BACKEND_API_BASE as string,
  /** Page hostnames on which the browser talks to the local dev backend directly. */
  loopbackHostnames: ["localhost", "127.0.0.1"],
}

type PageAddress = Pick<Location, "hostname" | "origin">

// The static prerender has no page, it only needs a parseable URL
const pageAddress: PageAddress = typeof window === "undefined" ? { hostname: "127.0.0.1", origin: "http://127.0.0.1" } : window.location

// The source of the next two functions runs inline in the page: they may use only their parameters and browser globals

/** The backend's address for a page, null in a desktop app without a chosen server; `desktop` is undefined in a browser. */
function resolveApiBase(page: PageAddress, desktop: DesktopSettings | undefined, addresses: typeof API_ADDRESSES): string | null {
  if (desktop) return desktop.serverOrigin && `${desktop.serverOrigin}/api`
  // Other hosts reach the dev stack through Tailscale Serve, which routes `/api` to the backend
  const unconfigured = addresses.loopbackHostnames.includes(page.hostname) ? addresses.localBackend : "/api"
  const base = addresses.configured || unconfigured
  return base.startsWith("/") ? `${page.origin}${base}` : base
}

function writeThemeStylesheet(base: string | null) {
  if (!base) return
  const link = document.createElement("link")
  link.rel = "stylesheet"
  link.href = `${base}/theme.css`
  // Written while the head is parsed, so it blocks the first paint as a static <link> would
  document.write(link.outerHTML)
}

/** The inline head script that loads the backend's color scheme before the first paint; nothing in a desktop app without a chosen server. */
export function themeStylesheetScript(): string {
  return `(${writeThemeStylesheet})((${resolveApiBase})(location, (${injectedSettings})(window), ${JSON.stringify(API_ADDRESSES)}))`
}

function apiBase(): string {
  const desktop = typeof window === "undefined" ? undefined : injectedSettings(window)
  const base = resolveApiBase(pageAddress, desktop, API_ADDRESSES)
  if (!base) throw new Error("No server address chosen yet: the desktop app asks for one before it reaches a backend")
  return base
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
