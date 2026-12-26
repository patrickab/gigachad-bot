// The frontend's one platform seam: the browser or the Tauri app (`desktop`, on Android too), resolved once at module load.
// - Feature code and the data layer import `platform` and never touch Tauri; eslint keeps `@tauri-apps/*` and the
//   Tauri globals inside this folder (contract desktop-app)
// - Desktop is chosen when Tauri injected its globals; during the static prerender (no `window`) it is the browser
// - Importing it in the desktop app installs the external-link handler (`desktop.ts`)
import { browserPlatform } from "./browser"
import { createDesktopPlatform, tauriInternals, type DesktopMode } from "./desktop"

export type { DesktopMode }

export type PlatformKind = "browser" | "desktop"
/** Features that need a desktop-class client; the backend's own checks (host access, Neovim installed) still apply on top. */
export type PlatformFeature = "neovim" | "terminal" | "jupyter" | "latex"

export interface NotificationDetails {
  body: string
  /** A new notification replaces the one shown under the same tag. */
  tag: string
  /** Runs on a click, after the window is focused; the click also closes the notification. */
  onClick: () => void
  /** Asked once the permission is settled: true drops the notification. */
  isObsolete: () => boolean
}

export interface Platform {
  readonly kind: PlatformKind
  /** Whether this platform can host `feature`. True for every feature in the browser and the app today. */
  hasFeature(feature: PlatformFeature): boolean
  /** The server origin the user chose (`https://host.tailnet.ts.net`, scheme + host [+ port], no path, no trailing slash); always null in the browser, null in the app before the first choice. Synchronous. */
  serverOrigin(): string | null
  /** Desktop only (rejects in the browser): store `origin` (normalized to the shape above) and restart the app, so every client reconnects to it. Settles only with a refusal, whose message says why. */
  setServerOrigin(origin: string): Promise<void>
  /** Desktop only (throws in the browser): `prod` shows the bundled app, `dev` loads the server origin's own frontend. */
  mode(): DesktopMode
  /** Desktop only (rejects in the browser): switch the mode and restart the app; `dev` needs a stored server origin. Settles only with a refusal. */
  setMode(mode: DesktopMode): Promise<void>
  /** Open an http(s) URL outside the app: a new browser tab, or the system browser in the desktop app. */
  openExternal(url: string): Promise<void>
  /** Show a system notification, asking for permission while the user has not decided; nothing when refused. */
  notify(title: string, details: NotificationDetails): Promise<void>
  /** Close the notification shown under `tag`; nothing in the desktop app, which cannot close one. */
  closeNotification(tag: string): void
  /** Let the user pick local files; resolves with none when cancelled. */
  pickFiles(options?: { multiple?: boolean; accept?: string }): Promise<File[]>
}

function resolvePlatform(): Platform {
  const internals = typeof window === "undefined" ? undefined : tauriInternals(window)
  return internals ? createDesktopPlatform(window, internals) : browserPlatform
}

export const platform: Platform = resolvePlatform()
