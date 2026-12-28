// Builds the backend's URLs: query strings, assets and media, SSE streams and WebSockets. Build one per use and do not keep
// it: the desktop app can change its server.
import type { CanvasEndpoint } from "./api/canvases"
import { getApiBase } from "./setup"

type QueryValue = string | number | boolean | string[] | undefined | null

export function encodePath(filename: string): string {
  return filename.split("/").map(encodeURIComponent).join("/")
}

/** Omits null, undefined and false. An array repeats its key. */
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

/** The preview image of slide primitive `id` (`<group>/<name>`) of template set `theme`; `version` changes whenever it is re-rendered. */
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

/** SSE feed of a share link's canvas. */
export function canvasMutationStreamUrl(endpoint: CanvasEndpoint, sinceRevision: number): string {
  return `${getApiBase()}${endpoint}/stream${toQuery({ sinceRevision })}`
}

/** WebSocket URL of the backend route at `path`, which starts with a slash below `/api`. */
export function apiWsUrl(path: string): string {
  return `${getApiBase().replace(/^http/, "ws")}${path}`
}

export function canvasSocketUrl(): string {
  return apiWsUrl("/canvases/ws")
}

export function neovimSessionUrl(): string {
  return apiWsUrl("/neovim/session")
}

export function terminalSessionUrl(): string {
  return apiWsUrl("/terminal/session")
}

export function threadsSocketUrl(): string {
  return apiWsUrl("/threads/ws")
}

export function threadBrowserUrl(threadId: string): string {
  return apiWsUrl(`/threads/${encodeURIComponent(threadId)}/browser`)
}

export function fileWatchUrl(): string {
  return apiWsUrl("/files/watch")
}
