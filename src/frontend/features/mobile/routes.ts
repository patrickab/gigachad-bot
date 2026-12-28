// Href builders of the phone UI's routes under `/m` (contract mobile-ui): the one place that names their paths and query params.
// - Static export: no dynamic segments, ids ride in the query string, encoded with `URLSearchParams`; a page reads them back
//   with `useSearchParams().get(<param>)`
// - Hrefs are app-relative: `next/link` and `useRouter` add the base path, raw URLs go through `appPath`

export type MobileFileKind = "document" | "pdf" | "architecture"

export const SESSIONS_HREF = "/m/sessions"
export const CANVASES_HREF = "/m/canvases"
export const WORKBENCH_HREF = "/m/workbench"
export const FILES_HREF = "/m/files"
export const FACTORY_HREF = "/m/factory"
export const NEW_HREF = "/m/new"
const CANVAS_PATH = "/m/canvas"

/** What the new-session screen starts. */
export type NewSessionKind = "agent" | "chat" | "task"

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
  return withQuery(CANVAS_PATH, { key })
}

/** One file's view by its kind; Back leads to `openedFrom`, the href of a canvas or of a screen of the files channel. */
export function fileHref(kind: MobileFileKind, path: string, openedFrom: string): string {
  return withQuery("/m/file", { kind, path, from: openedFrom })
}

/** Where Back leads from a file view whose address carries `openedFrom`: the canvases for none and for any other page. */
export function fileBackHref(openedFrom: string | null): string {
  const page = openedFrom?.split("?", 1)[0]
  // The address may come from outside: only an exact match keeps Back inside the phone UI
  const isOpenerPage = page === CANVAS_PATH || page === FILES_HREF
  return openedFrom && isOpenerPage ? openedFrom : CANVASES_HREF
}

/** One file of a file root by its disk path, shown by its type; the page reads `path`. */
export function diskFileHref(path: string): string {
  return withQuery("/m/file", { path })
}

/** One folder of a file root; the page reads `path`. */
export function folderHref(path: string): string {
  return withQuery(FILES_HREF, { path })
}

/** One project's documents; the page reads `project`. */
export function projectHref(slug: string): string {
  return withQuery(FILES_HREF, { project: slug })
}

/** One factory task; the page reads `repo` and `id`. */
export function taskHref(repo: string, id: string): string {
  return withQuery("/m/task", { repo, id })
}

/** One factory wave; the page reads `repo` and `id`. */
export function waveHref(repo: string, id: string): string {
  return withQuery("/m/wave", { repo, id })
}

/** The new-session screen, set up for a kind, a folder and a first text; the page reads `kind`, `repo` and `text`. */
export function newSessionHref(setup: { kind?: NewSessionKind; repo?: string; text?: string }): string {
  return withQuery(NEW_HREF, Object.fromEntries(Object.entries(setup).filter(([, value]) => value !== undefined)))
}

/** One workbench document by its listed path; the page reads `path`. */
export function documentHref(path: string): string {
  return withQuery("/m/document", { path })
}
