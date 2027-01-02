// The platform of the Tauri app on Linux, Windows and Android; "desktop" names all three.
// Creating it also opens external links in the system browser, applies the page zoom and updates the app, on Windows after a click.
import { closeWebNotification, notifyThroughWebApi, pickFilesThroughInput } from "./browser"
import type { Platform } from "./index"
import { OWN_WHEEL_ATTRIBUTE } from "../wheelGestures"

/** The part of `window.__TAURI_INTERNALS__` this platform calls. */
export interface TauriInternals {
  invoke(command: string, args?: Record<string, unknown>): Promise<unknown>
}

export type DesktopMode = "prod" | "dev"

export interface DesktopSettings {
  mode: DesktopMode
  serverOrigin: string | null
}

/** `os` is Rust's `std::env::consts::OS`. */
type InjectedGlobal = DesktopSettings & { os?: string }
type TauriWindow = Window & { __TAURI_INTERNALS__?: TauriInternals; __GIGACHAD_DESKTOP__?: InjectedGlobal }

export const ZOOM_STORAGE_KEY = "page-zoom"
// WebKitGTK renders at the desktop's scale only, where text is too small to read
export const DEFAULT_ZOOM = 1.25
const ZOOM_STEP = 0.1
const ZOOM_RANGE = [0.5, 3] as const

const WEB_PROTOCOLS = ["http:", "https:"]
const HAS_SCHEME = /^[a-z][a-z\d+.-]*:\/\//i
// Quotes, backticks and angle brackets a pasted address (e.g. from Markdown) often carries around it
const WRAPPING = /^[\s`'"<]+|[\s`'">]+$/g
const HOSTNAME = /^(\[[\da-f:.]+\]|[a-z\d.-]+)$/i

const UPDATE_PILL_ID = "desktop-updating"

type UpdateCheck = { kind: "none" } | { kind: "available"; version: string }

/** Tauri's internals when the page runs inside the desktop app, else undefined. */
export function tauriInternals(page: Window): TauriInternals | undefined {
  return (page as TauriWindow).__TAURI_INTERNALS__
}

/** `input` as scheme, host and port: https when no scheme is typed, any path dropped. Throws when it is no web address. */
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

/** The settings the app injects before any script of a page, undefined in a browser. */
// Its source also runs inline in the page (`themeStylesheetScript`): it may use only its parameter
export function injectedSettings(page: Window): InjectedGlobal | undefined {
  return (page as TauriWindow).__GIGACHAD_DESKTOP__
}

/** Store settings and restart the app; rejects with the refusal's reason. */
async function setDesktopSettings(internals: TauriInternals, settings: Partial<DesktopSettings>): Promise<void> {
  try {
    await internals.invoke("desktop_settings_set", settings)
  } catch (refusal) {
    throw refusal instanceof Error ? refusal : new Error(String(refusal))
  }
}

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
// The opener plugin's own link handler stays off in Rust, else a link opens twice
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

export function storedZoom(): number {
  const stored = Number(localStorage.getItem(ZOOM_STORAGE_KEY))
  return stored >= ZOOM_RANGE[0] && stored <= ZOOM_RANGE[1] ? stored : DEFAULT_ZOOM
}

// Physical keys, for a `key` changed by Shift or the numpad
const ZOOM_IN_CODES = ["Equal", "NumpadAdd"]
const ZOOM_OUT_CODES = ["Minus", "NumpadSubtract"]
const ZOOM_RESET_CODES = ["Digit0", "Numpad0"]

/** The zoom a key press asks for, null when the key is no zoom key. */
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
    // This handler runs before the element's own, so the element cannot claim the event itself
    const isOverOwnZoom = event.target instanceof Element && event.target.closest(`[${OWN_WHEEL_ATTRIBUTE}]`) !== null
    if (isOverOwnZoom) return
    const next = zoom + (event.deltaY < 0 ? ZOOM_STEP : -ZOOM_STEP)
    set(Math.round(Math.min(ZOOM_RANGE[1], Math.max(ZOOM_RANGE[0], next)) * 100) / 100)
  }
  // A hot reload creates the platform again: replace the handlers of the first. Capture phase, so no other handler can swallow the zoom keys
  const holder = page as Window & { __zoomKeys?: (event: KeyboardEvent) => void; __zoomWheel?: (event: WheelEvent) => void }
  if (holder.__zoomKeys) page.removeEventListener("keydown", holder.__zoomKeys, true)
  if (holder.__zoomWheel) page.removeEventListener("wheel", holder.__zoomWheel, true)
  holder.__zoomKeys = onKey
  holder.__zoomWheel = onWheel
  page.addEventListener("keydown", onKey, true)
  page.addEventListener("wheel", onWheel, { capture: true, passive: false })
}

/** Show the update pill in the window's corner, in place of an earlier one. */
function showUpdatePill(page: Window, ...content: (string | Node)[]): HTMLElement {
  page.document.getElementById(UPDATE_PILL_ID)?.remove()
  const pill = page.document.createElement("div")
  pill.id = UPDATE_PILL_ID
  pill.append(...content)
  Object.assign(pill.style, {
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
  })
  // The module may load before `<body>` exists
  ;(page.document.body ?? page.document.documentElement).append(pill)
  return pill
}

function createPillButton(page: Window, text: string): HTMLButtonElement {
  const button = page.document.createElement("button")
  button.textContent = text
  button.style.cursor = "pointer"
  return button
}

/** Offer the update until the user accepts it (true) or puts it away for this page load (false). */
function offerUpdate(page: Window): Promise<boolean> {
  const accept = createPillButton(page, "Update and restart")
  const dismiss = createPillButton(page, "✕")
  dismiss.setAttribute("aria-label", "Later")
  dismiss.style.marginLeft = "10px"
  const pill = showUpdatePill(page, accept, dismiss)
  return new Promise((resolve) => {
    accept.addEventListener("click", () => resolve(true), { once: true })
    dismiss.addEventListener(
      "click",
      () => {
        pill.remove()
        resolve(false)
      },
      { once: true },
    )
  })
}

function showUpdatingPill(page: Window): HTMLElement {
  const pill = showUpdatePill(page, "Updating…")
  pill.setAttribute("role", "status")
  pill.style.pointerEvents = "none"
  return pill
}

/** Install a newer app build if there is one: Linux runs it from the next start, Android installs it once the app is left. */
async function updateApp(page: Window, internals: TauriInternals, os: string | undefined): Promise<void> {
  let updatingPill: HTMLElement | undefined
  try {
    const check = (await internals.invoke("desktop_update_check")) as UpdateCheck
    if (check.kind !== "available") return
    // The Windows installer ends the app, and with it a running chat reply and unsent text
    if (os === "windows" && !(await offerUpdate(page))) return
    updatingPill = showUpdatingPill(page)
    await internals.invoke("desktop_update_install")
  } catch (error) {
    console.warn("desktop update failed", error)
  } finally {
    updatingPill?.remove()
  }
}

export function createDesktopPlatform(page: Window, internals: TauriInternals): Platform {
  const settings = injectedSettings(page)
  if (!settings) throw new Error("The desktop app injected no settings (`__GIGACHAD_DESKTOP__`) into this page")
  const openExternal = async (url: string) => {
    const protocol = parseUrl(url)?.protocol
    if (!protocol || !WEB_PROTOCOLS.includes(protocol)) {
      throw new Error(`openExternal opens http(s) URLs only, got "${url}"`)
    }
    await internals.invoke("plugin:opener|open_url", { url })
  }
  installExternalLinkHandler(page, openExternal)
  // Android's webview has no zoom command
  if (settings.os !== "android") installZoom(page, internals)
  if (settings.serverOrigin) void updateApp(page, internals, settings.os)
  return {
    kind: "desktop",
    serverOrigin: () => settings.serverOrigin,
    setServerOrigin: async (origin) => {
      const serverOrigin = normalizeServerOrigin(origin)
      assertReachableFrom(page, serverOrigin)
      await setDesktopSettings(internals, { serverOrigin })
    },
    mode: () => settings.mode,
    setMode: (mode) => setDesktopSettings(internals, { mode }),
    openExternal,
    notify: notifyThroughWebApi,
    closeNotification: closeWebNotification,
    pickFiles: pickFilesThroughInput,
  }
}
