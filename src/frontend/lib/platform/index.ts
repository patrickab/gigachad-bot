// What differs between the browser and the Tauri app (`desktop`, on Android too), behind one object.
// Importing it in the app also starts external links, page zoom and the update check.
import { browserPlatform } from "./browser"
import { createDesktopPlatform, tauriInternals, type DesktopMode } from "./desktop"

export type { DesktopMode }

export type PlatformKind = "browser" | "desktop"

export interface NotificationDetails {
  body: string
  /** A new notification replaces the one shown under the same tag. */
  tag: string
  /** Runs on a click, after the window is focused; never in the desktop app. */
  onClick: () => void
  /** Asked once the permission is settled: true drops the notification. */
  isObsolete: () => boolean
}

export interface Platform {
  readonly kind: PlatformKind
  /** The server the user chose, such as `https://host.tailnet.ts.net`; null in the browser and before the first choice. */
  serverOrigin(): string | null
  /** Desktop only, rejects in the browser: store `origin` and restart the app. Count only on a refusal, whose message says why. */
  setServerOrigin(origin: string): Promise<void>
  /** Desktop only, throws in the browser: `prod` shows the bundled frontend, `dev` the server's own. */
  mode(): DesktopMode
  /** Desktop only, rejects in the browser: store the mode and restart the app. Count only on a refusal; `dev` needs a chosen server. */
  setMode(mode: DesktopMode): Promise<void>
  /** Open an http(s) URL outside the app: a new browser tab, or the system browser in the desktop app. */
  openExternal(url: string): Promise<void>
  /** Show a system notification, asking the user for permission first; nothing when refused. */
  notify(title: string, details: NotificationDetails): Promise<void>
  /** Does nothing in the desktop app, which cannot close a notification. */
  closeNotification(tag: string): void
  /** Let the user pick local files; resolves with none when cancelled. */
  pickFiles(options?: { multiple?: boolean; accept?: string }): Promise<File[]>
}

function resolvePlatform(): Platform {
  // The static prerender has no window
  const internals = typeof window === "undefined" ? undefined : tauriInternals(window)
  return internals ? createDesktopPlatform(window, internals) : browserPlatform
}

export const platform: Platform = resolvePlatform()
