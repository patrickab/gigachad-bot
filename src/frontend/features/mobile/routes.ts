// Href builders of the phone UI's routes under `/m` (contract mobile-ui): the one place that names their paths and query params.
// - Static export: no dynamic segments, ids ride in the query string, encoded with `URLSearchParams`; a page reads them back
//   with `useSearchParams().get(<param>)`
// - Hrefs are app-relative: `next/link` and `useRouter` add the base path, raw URLs go through `appPath`

export type MobileFileKind = "document" | "pdf" | "architecture"

export const SESSIONS_HREF = "/m/sessions"
export const CANVASES_HREF = "/m/canvases"
export const WORKBENCH_HREF = "/m/workbench"

function withQuery(path: string, params: Record<string, string>): string {
  return `${path}?${new URLSearchParams(params)}`
}

/** One thread's session; the page reads `id`. */
export function threadHref(threadId: string): string {
  return withQuery("/m/thread", { id: threadId })
}

/** One chat session by its history file; the page reads `file`. */
export function chatHref(historyFile: string): string {
  return withQuery("/m/chat", { file: historyFile })
}

/** One canvas by its stored key or a disk path starting with `/`; the page reads `key`. */
export function canvasHref(key: string): string {
  return withQuery("/m/canvas", { key })
}

/** One attachment's file view; the page reads `kind` and `path`. */
export function fileHref(kind: MobileFileKind, path: string): string {
  return withQuery("/m/file", { kind, path })
}

/** One workbench document by its listed path; the page reads `path`. */
export function documentHref(path: string): string {
  return withQuery("/m/document", { path })
}
