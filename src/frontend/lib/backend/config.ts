// The backend's address for every HTTP, SSE and WebSocket client (`getApiBase()`, read at call time), plus app-wide
// setting keys.
// - Desktop app (contract desktop-app): the server origin the user chose through `@/lib/platform`, plus `/api`; it
//   throws before one is chosen, the app entry shows the server-address prompt instead of making requests
// - Browser: `NEXT_PUBLIC_API_BASE` when set at build, else the page's `/api`, or the local dev backend on a loopback page
// - Importing `@/lib/platform` here installs its external-link handler in the app, whichever views are mounted
// - `app/layout.tsx` mirrors these rules in an inline script that loads the theme stylesheet before hydration
import { platform } from "@/lib/platform"

/** Page hostnames on which the browser talks to the local dev backend directly. */
export const LOOPBACK_HOSTNAMES = ["localhost", "127.0.0.1"]
export const LOCAL_BACKEND_API_BASE = "http://127.0.0.1:8001/api"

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

export function getApiBase(): string {
  if (platform.kind === "browser") return browserApiBase
  const serverOrigin = platform.serverOrigin()
  if (!serverOrigin) throw new Error("No server address chosen yet: the desktop app asks for one before it reaches a backend")
  return `${serverOrigin}/api`
}

export const REASONING_LEVELS = ["none", "low", "medium", "high"] as const

export const STORAGE_KEY_THEME = "theme"
export const STORAGE_KEY_GLASS = "glass"
export const STORAGE_KEY_NEOVIM = "neovim"
