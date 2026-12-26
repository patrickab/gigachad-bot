// The platform of the Tauri app (Linux, Windows and Android; "desktop" names all three), over the globals Tauri injects (no `@tauri-apps/*` package, contract desktop-app).
// - Plugin commands called: `plugin:opener|open_url` (openExternal and the external-link handler); notifications go
//   through the notification plugin's Web Notification shim (`browser.ts`)
// - Creating it installs the one external-link handler: clicks on links and `window.open` calls to http(s) URLs of
//   another origin open in the system browser; the opener plugin's own link handler must stay off in Rust, or a
//   link opens twice
// - Mode and server origin (contract desktop-mode) come from `window.__GIGACHAD_DESKTOP__`, which the Tauri side defines
//   before any page script, so reading them needs no startup await; they are written only through the
//   `desktop_settings_set` command, which restarts the app: the calling page may be gone before it settles, only a
//   rejection (the refusal's reason) ever comes back
// - Migration, once: a page with no injected server origin but the old `localStorage` key passes it to
//   `desktop_settings_set` and drops the key; nothing else reads that key
// - Creating it applies the stored page zoom (`core:webview:allow-set-webview-zoom`) and installs Ctrl+= / Ctrl+- /
//   Ctrl+0 to change it; the zoom lives in `localStorage` too. Ctrl+wheel changes it as well, except over an element
//   that marks itself with `OWN_WHEEL_ATTRIBUTE`. Not on Android: its webview has no such command, and the phone UI fits the screen
// - Creating it with a stored server origin runs the one update check of this page load (`desktop_update_check`, no arguments), and
//   on `available` shows an app-wide "Updating…" pill and calls `desktop_update_install`, which relaunches the app on
//   success (Android installs it after the app is left); failures only `console.warn` and remove the pill. Never later in a session: a running turn stays untouched
import { closeWebNotification, notifyThroughWebApi, pickFilesThroughInput } from "./browser"
import type { Platform } from "./index"

/** The part of `window.__TAURI_INTERNALS__` this platform calls. */
export interface TauriInternals {
  invoke(command: string, args?: Record<string, unknown>): Promise<unknown>
}

export type DesktopMode = "prod" | "dev"

/** What the Tauri side injects as `window.__GIGACHAD_DESKTOP__` (contract desktop-mode). */
export interface DesktopSettings {
  mode: DesktopMode
  serverOrigin: string | null
}

/** `os` is Rust's `std::env::consts::OS`. */
type InjectedGlobal = DesktopSettings & { os?: string }
type TauriWindow = Window & { __TAURI_INTERNALS__?: TauriInternals; __GIGACHAD_DESKTOP__?: InjectedGlobal }

// The contract's reading of a missing settings file; the bundled page and the app ship together, so the global is
// absent only in tests that fake no settings
const DEFAULT_DESKTOP_SETTINGS: InjectedGlobal = { mode: "prod", serverOrigin: null }

/** The old place of the server origin, read once for the migration only. */
export const SERVER_ORIGIN_STORAGE_KEY = "server-origin"
export const ZOOM_STORAGE_KEY = "page-zoom"
// WebKitGTK renders at the desktop's scale only; the app's own default is a step larger so text stays readable
export const DEFAULT_ZOOM = 1.25
const ZOOM_STEP = 0.1
const ZOOM_RANGE = [0.5, 3] as const
/**
 * Marks an element that zooms itself: Ctrl+wheel and pinches inside it leave the app's zoom alone.
 * Set by `useWheelGestures`, read by this platform's wheel handler.
 */
export const OWN_WHEEL_ATTRIBUTE = "data-own-wheel"

const WEB_PROTOCOLS = ["http:", "https:"]
const HAS_SCHEME = /^[a-z][a-z\d+.-]*:\/\//i
// Quotes, backticks and angle brackets a pasted address (e.g. from Markdown) often carries around it
const WRAPPING = /^[\s`'"<]+|[\s`'">]+$/g
const HOSTNAME = /^(\[[\da-f:.]+\]|[a-z\d.-]+)$/i

export const UPDATING_INDICATOR_ID = "desktop-updating"

type UpdateCheck = { kind: "none" } | { kind: "available"; version: string }

/** Tauri's internals when the page runs inside the desktop app, else undefined. */
export function tauriInternals(page: Window): TauriInternals | undefined {
  return (page as TauriWindow).__TAURI_INTERNALS__
}

/** `input` as scheme + host [+ port]: https when no scheme is typed, any path (`/`, `/api`) dropped. */
export function normalizeServerOrigin(input: string): string {
  const trimmed = input.replace(WRAPPING, "")
  const withScheme = HAS_SCHEME.test(trimmed) ? trimmed : `https://${trimmed}`
  let url: URL
  try {
    url = new URL(withScheme)
  } catch {
    throw new Error(`Not a server address: "${input}"; expected a host such as https://host.tailnet.ts.net`)
  }
  if (!WEB_PROTOCOLS.includes(url.protocol)) throw new Error(`A server address is http or https, got "${input}"`)
  if (!HOSTNAME.test(url.hostname)) {
    throw new Error(`Not a server address: "${input}"; expected a host such as https://host.tailnet.ts.net`)
  }
  return url.origin
}

/** Hosts a page on https may call over plain http. */
const LOOPBACK_HOST = /^(localhost|.+\.localhost|127(\.\d+){3}|\[::1\])$/

/** Refuse an address whose every request the webview would block as mixed content (`https://tauri.localhost`, Windows and Android). */
function assertReachableFrom(page: Window, serverOrigin: string): void {
  const { protocol, hostname } = new URL(serverOrigin)
  if (page.location.protocol !== "https:" || protocol !== "http:" || LOOPBACK_HOST.test(hostname)) return
  throw new Error(`On this system the app reaches a server only over https, got "${serverOrigin}"`)
}

/** The settings the Tauri side injected for this page load. */
function injectedSettings(page: Window): InjectedGlobal {
  return (page as TauriWindow).__GIGACHAD_DESKTOP__ ?? DEFAULT_DESKTOP_SETTINGS
}

/** Store settings through the Tauri side, which restarts the app; rejects with the refusal's reason as an Error. */
async function setDesktopSettings(internals: TauriInternals, settings: Partial<DesktopSettings>): Promise<void> {
  try {
    await internals.invoke("desktop_settings_set", settings)
  } catch (refusal) {
    throw refusal instanceof Error ? refusal : new Error(String(refusal))
  }
}

/** Hand an old `localStorage` server origin to the Tauri side once, when none is injected; an invalid one is dropped. */
function migrateStoredServerOrigin(page: Window, internals: TauriInternals): void {
  const stored = localStorage.getItem(SERVER_ORIGIN_STORAGE_KEY)
  if (stored === null || injectedSettings(page).serverOrigin !== null) return
  localStorage.removeItem(SERVER_ORIGIN_STORAGE_KEY)
  let serverOrigin: string
  try {
    serverOrigin = normalizeServerOrigin(stored)
  } catch {
    return
  }
  setDesktopSettings(internals, { serverOrigin }).catch((error) => console.warn("server origin migration failed", error))
}

/** `url` resolved against `base`, null when it is no URL. */
function parseUrl(url: string | URL, base?: string): URL | null {
  try {
    return new URL(url, base)
  } catch {
    return null
  }
}

/** `url` resolved against the page when it is an http(s) URL of another origin, else null. */
function externalWebUrl(page: Window, url: string | URL | undefined): string | null {
  if (url === undefined || url === "") return null
  const resolved = parseUrl(url, page.location.href)
  const isExternal = resolved && WEB_PROTOCOLS.includes(resolved.protocol) && resolved.origin !== page.location.origin
  return isExternal ? resolved.href : null
}

/** Route link clicks and `window.open` calls to external http(s) URLs through `openExternal`. */
function installExternalLinkHandler(page: Window, openExternal: (url: string) => Promise<void>): void {
  // Bubbling on the document: React's handlers (on the root) run first, a link they took over stays theirs
  page.document.addEventListener("click", (event) => {
    if (event.defaultPrevented || !(event.target instanceof Element)) return
    const anchor = event.target.closest("a[href]")
    const url = anchor && externalWebUrl(page, anchor.getAttribute("href") ?? undefined)
    if (!url) return
    event.preventDefault()
    void openExternal(url)
  })
  const openInWebview = page.open.bind(page)
  page.open = (url, target, features) => {
    const external = externalWebUrl(page, url)
    if (!external) return openInWebview(url, target, features)
    void openExternal(external)
    return null
  }
}

/** The stored page zoom, the default when none or no valid one is stored. */
export function storedZoom(): number {
  const stored = Number(localStorage.getItem(ZOOM_STORAGE_KEY))
  return stored >= ZOOM_RANGE[0] && stored <= ZOOM_RANGE[1] ? stored : DEFAULT_ZOOM
}

/** The zoom a key press asks for, null when the key is no zoom key. */
// Physical keys (`code`) too, in case WebKitGTK reports a different `key` (Shift held, numpad)
const ZOOM_IN_CODES = ["Equal", "NumpadAdd"]
const ZOOM_OUT_CODES = ["Minus", "NumpadSubtract"]
const ZOOM_RESET_CODES = ["Digit0", "Numpad0"]
export function zoomForKey(
  event: Pick<KeyboardEvent, "ctrlKey" | "metaKey" | "altKey" | "key"> & { code?: string },
  current: number,
): number | null {
  if (!(event.ctrlKey || event.metaKey) || event.altKey) return null
  const code = event.code ?? ""
  const next =
    event.key === "=" || event.key === "+" || ZOOM_IN_CODES.includes(code) ? current + ZOOM_STEP
    : event.key === "-" || event.key === "_" || ZOOM_OUT_CODES.includes(code) ? current - ZOOM_STEP
    : event.key === "0" || ZOOM_RESET_CODES.includes(code) ? DEFAULT_ZOOM
    : null
  if (next === null) return null
  return Math.round(Math.min(ZOOM_RANGE[1], Math.max(ZOOM_RANGE[0], next)) * 100) / 100
}

/** Apply the stored zoom and let Ctrl+= / Ctrl+- / Ctrl+0 and Ctrl+wheel change it. */
function installZoom(page: Window, internals: TauriInternals): void {
  const apply = (value: number) =>
    internals.invoke("plugin:webview|set_webview_zoom", { value }).catch((error) => console.warn("page zoom failed", error))
  let zoom = storedZoom()
  const set = (next: number) => {
    zoom = next
    localStorage.setItem(ZOOM_STORAGE_KEY, String(zoom))
    void apply(zoom)
  }
  void apply(zoom)
  const onKey = (event: KeyboardEvent) => {
    const next = zoomForKey(event, zoom)
    if (next === null) return
    event.preventDefault()
    event.stopPropagation()
    set(next)
  }
  const onWheel = (event: WheelEvent) => {
    if (!event.ctrlKey || event.deltaY === 0) return
    event.preventDefault()
    // This handler runs before the surface's own (capture on the window), so the surface cannot claim the event itself
    const isOverOwnZoom = event.target instanceof Element && event.target.closest(`[${OWN_WHEEL_ATTRIBUTE}]`) !== null
    if (isOverOwnZoom) return
    const next = zoom + (event.deltaY < 0 ? ZOOM_STEP : -ZOOM_STEP)
    set(Math.round(Math.min(ZOOM_RANGE[1], Math.max(ZOOM_RANGE[0], next)) * 100) / 100)
  }
  // One handler pair per page: a second creation (e.g. a module reload) replaces the first. Capture phase, so an
  // editor or shortcut handler that stops the event cannot swallow the zoom keys
  const holder = page as Window & { __zoomKeys?: (event: KeyboardEvent) => void; __zoomWheel?: (event: WheelEvent) => void }
  if (holder.__zoomKeys) page.removeEventListener("keydown", holder.__zoomKeys, true)
  if (holder.__zoomWheel) page.removeEventListener("wheel", holder.__zoomWheel, true)
  holder.__zoomKeys = onKey
  holder.__zoomWheel = onWheel
  page.addEventListener("keydown", onKey, true)
  page.addEventListener("wheel", onWheel, { capture: true, passive: false })
}

/** Show a small fixed "Updating…" pill in the app's look; returns its removal. */
function showUpdatingIndicator(page: Window): () => void {
  const indicator = page.document.createElement("div")
  indicator.id = UPDATING_INDICATOR_ID
  indicator.setAttribute("role", "status")
  indicator.textContent = "Updating…"
  Object.assign(indicator.style, {
    position: "fixed",
    bottom: "12px",
    right: "12px",
    zIndex: "2147483647",
    padding: "4px 10px",
    borderRadius: "9999px",
    fontSize: "12px",
    background: "var(--surface-elevated)",
    color: "var(--ink-muted)",
    border: "1px solid var(--divider)",
    pointerEvents: "none",
  })
  // The module may load before `<body>` exists
  ;(page.document.body ?? page.document.documentElement).append(indicator)
  return () => indicator.remove()
}

/** Check once for a newer app build and install it; the app relaunches on success. */
async function updateApp(page: Window, internals: TauriInternals): Promise<void> {
  let removeIndicator: (() => void) | undefined
  try {
    const check = (await internals.invoke("desktop_update_check")) as UpdateCheck
    if (check.kind !== "available") return
    removeIndicator = showUpdatingIndicator(page)
    await internals.invoke("desktop_update_install")
  } catch (error) {
    console.warn("desktop update failed", error)
  } finally {
    removeIndicator?.()
  }
}

export function createDesktopPlatform(page: Window, internals: TauriInternals): Platform {
  const openExternal = async (url: string) => {
    const protocol = parseUrl(url)?.protocol
    if (!protocol || !WEB_PROTOCOLS.includes(protocol)) {
      throw new Error(`openExternal opens http(s) URLs only, got "${url}"`)
    }
    await internals.invoke("plugin:opener|open_url", { url })
  }
  installExternalLinkHandler(page, openExternal)
  if (injectedSettings(page).os !== "android") installZoom(page, internals)
  migrateStoredServerOrigin(page, internals)
  if (injectedSettings(page).serverOrigin) void updateApp(page, internals)
  return {
    kind: "desktop",
    hasFeature: () => true,
    serverOrigin: () => injectedSettings(page).serverOrigin,
    setServerOrigin: async (origin) => {
      const serverOrigin = normalizeServerOrigin(origin)
      assertReachableFrom(page, serverOrigin)
      await setDesktopSettings(internals, { serverOrigin })
    },
    mode: () => injectedSettings(page).mode,
    setMode: (mode) => setDesktopSettings(internals, { mode }),
    openExternal,
    notify: notifyThroughWebApi,
    closeNotification: closeWebNotification,
    pickFiles: pickFilesThroughInput,
  }
}
