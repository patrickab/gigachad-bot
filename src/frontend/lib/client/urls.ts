// URL builders for the backend: query strings, asset and media URLs, SSE streams and WebSocket endpoints.
// - Every URL starts from `getApiBase()`, read at call time (the desktop app picks its server late); WebSockets switch its scheme to ws(s)
// - Asset URLs use database-native namespaces, never the local filesystem layout
// - `toQuery` omits null, undefined and false: a false flag is never sent
import type { CanvasEndpoint } from "./api/canvases"
import { getApiBase } from "./setup"

type QueryValue = string | number | boolean | string[] | undefined | null

export function encodePath(filename: string): string {
  return filename.split("/").map(encodeURIComponent).join("/")
}

/** Omits null, undefined and false. Arrays repeat the key. true becomes "true". */
export function toQuery(params: Record<string, QueryValue>): string {
  const usp = new URLSearchParams()
  for (const [k, v] of Object.entries(params)) {
    if (v === undefined || v === null || v === false) continue
    if (Array.isArray(v)) v.forEach((item) => usp.append(k, item))
    else usp.set(k, v === true ? "true" : String(v))
  }
  const s = usp.toString()
  return s ? `?${s}` : ""
}

/** What the backend's root-relative paths (`/api/assets/...`) resolve against: its origin, plus the prefix a proxy serves it under. */
export function apiRoot(): string {
  return getApiBase().replace(/\/api$/, "")
}

// Asset URLs use database-native namespaces. Local filesystem layout is never
// part of the persisted attachment identity.
function uploadsBase(chatId: string, slug: string | null): string {
  const chat = encodeURIComponent(chatId)
  const prefix = slug
    ? `attachment/project/${encodeURIComponent(slug)}/chat/${chat}`
    : `attachment/chat/${chat}`
  return `${getApiBase()}/assets/${prefix}`
}

/** Point MinerU's relative `images/<name>` markdown refs at the per-user library cache, keyed by the PDF's stem. */
export function rewriteImages(content: string, pdfName: string): string {
  const stem = encodeURIComponent(pdfName.replace(/\.pdf$/i, ""))
  return content.replace(/\(images\/([^)]+)\)/g, `(${getApiBase()}/assets/Mineru/images/${stem}/$1)`)
}

export function chatFileUrl(chatId: string, filename: string, slug: string | null = null): string {
  return `${uploadsBase(chatId, slug)}/${encodeURIComponent(filename)}`
}

/** Direct URL to a file's raw bytes (images, PDFs), usable as an `<img>`/PDF src; a new `version` makes the browser read a changed file again. */
export function fileViewerRawUrl(path: string, version = 0): string {
  const url = `${getApiBase()}/fileviewer/raw?path=${encodeURIComponent(path)}`
  return version === 0 ? url : `${url}&version=${version}`
}

/** A widget of a thread as a page of its own, in a sandbox without access to the app. */
export function threadWidgetPageUrl(threadId: string, widget: string): string {
  return `${getApiBase()}/threads/${encodeURIComponent(threadId)}/widgets/${encodeURIComponent(widget)}/page`
}

/** URL of the preview image of slide primitive `id` (`<group>/<name>`) of template set `theme`, `version` changes whenever it is re-rendered. */
export function latexPreviewUrl(theme: string, id: string, version: number): string {
  return `${getApiBase()}/latex/templates/${encodeURIComponent(theme)}/previews/${encodePath(id)}.png${toQuery({ v: version })}`
}

/** The repo-map explorer's page on `repository`, by its name in the repo map. */
export function repoMapExplorerUrl(repository: string): string {
  return `${getApiBase()}/repo-map/explorer/#/${encodeURIComponent(repository)}`
}

export function sandboxAssetUrl(assetPath: string): string {
  return `${getApiBase()}/assets/${encodePath(assetPath)}`
}

/** SSE feed of a share link's canvas, see `backend/routes/share_links.py`. */
export function canvasMutationStreamUrl(endpoint: CanvasEndpoint, sinceRevision: number): string {
  return `${getApiBase()}${endpoint}/stream${toQuery({ sinceRevision })}`
}

/** WebSocket URL of the backend route at `path` (with its leading slash): the backend base URL with its scheme switched to ws(s). */
export function apiWsUrl(path: string): string {
  return `${getApiBase().replace(/^http/, "ws")}${path}`
}

/** The page's one WebSocket for the canvases it follows, see `backend/routes/canvases.py`. */
export function canvasSocketUrl(): string {
  return apiWsUrl("/canvases/ws")
}

/** WebSocket for one Neovim terminal session, see `backend/routes/neovim.py`. */
export function neovimSessionUrl(): string {
  return apiWsUrl("/neovim/session")
}

/** WebSocket for one shell terminal session, see `backend/routes/terminal.py`. */
export function terminalSessionUrl(): string {
  return apiWsUrl("/terminal/session")
}

/** The page's one WebSocket for agent threads, every watched thread multiplexed by `threadId`, see `backend/routes/threads.py`. */
export function threadsSocketUrl(): string {
  return apiWsUrl("/threads/ws")
}

/** WebSocket streaming one thread's browser and taking the owner's input, see `backend/routes/threads.py`. */
export function threadBrowserUrl(threadId: string): string {
  return apiWsUrl(`/threads/${encodeURIComponent(threadId)}/browser`)
}

/** WebSocket that pushes the changes of watched disk files, see `backend/routes/file_watch.py`. */
export function fileWatchUrl(): string {
  return apiWsUrl("/files/watch")
}
