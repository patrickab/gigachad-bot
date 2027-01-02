// The addresses of the phone UI's pages under `/m`. The static export has no dynamic segments, so ids ride in the query string;
// hrefs are app-relative, raw URLs go through `appPath`.
import { appPath } from "@/lib/paths"

export type MobileFileKind = "document" | "pdf" | "architecture"

export const SESSIONS_HREF = "/m/sessions"
export const CANVASES_HREF = "/m/canvases"
export const WORKBENCH_HREF = "/m/workbench"
export const FILES_HREF = "/m/files"
export const FACTORY_HREF = "/m/factory"
export const NEW_HREF = "/m/new"
const CANVAS_PATH = "/m/canvas"
const THREAD_PATH = "/m/thread"

export type NewSessionKind = "agent" | "chat" | "task"

function withQuery(path: string, params: Record<string, string>): string {
  return `${path}?${new URLSearchParams(params)}`
}

export function threadHref(threadId: string): string {
  return withQuery(THREAD_PATH, { id: threadId })
}

/** The thread a page's address shows, null for any page but a thread's. */
export function threadOfAddress({ pathname, search }: Pick<Location, "pathname" | "search">): string | null {
  return pathname === appPath(THREAD_PATH) ? new URLSearchParams(search).get("id") : null
}

export function chatHref(historyFile: string): string {
  return withQuery("/m/chat", { file: historyFile })
}

/** `key` is a stored canvas's key or a disk path starting with `/`. */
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

export function diskFileHref(path: string): string {
  return withQuery("/m/file", { path })
}

export function folderHref(path: string): string {
  return withQuery(FILES_HREF, { path })
}

export function projectHref(slug: string): string {
  return withQuery(FILES_HREF, { project: slug })
}

export function taskHref(repo: string, id: string): string {
  return withQuery("/m/task", { repo, id })
}

export function waveHref(repo: string, id: string): string {
  return withQuery("/m/wave", { repo, id })
}

export function newSessionHref(setup: { kind?: NewSessionKind; repo?: string; text?: string }): string {
  return withQuery(NEW_HREF, Object.fromEntries(Object.entries(setup).filter(([, value]) => value !== undefined)))
}

export function documentHref(path: string): string {
  return withQuery("/m/document", { path })
}
