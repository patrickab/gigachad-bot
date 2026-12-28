// The addresses of the phone UI's pages under `/m`. The static export has no dynamic segments, so ids ride in the query string;
// hrefs are app-relative, raw URLs go through `appPath`.

export type MobileFileKind = "document" | "pdf" | "architecture"

export const SESSIONS_HREF = "/m/sessions"
export const CANVASES_HREF = "/m/canvases"
export const WORKBENCH_HREF = "/m/workbench"
export const FILES_HREF = "/m/files"
export const FACTORY_HREF = "/m/factory"
export const NEW_HREF = "/m/new"

export type NewSessionKind = "agent" | "chat" | "task"

function withQuery(path: string, params: Record<string, string>): string {
  return `${path}?${new URLSearchParams(params)}`
}

export function threadHref(threadId: string): string {
  return withQuery("/m/thread", { id: threadId })
}

export function chatHref(historyFile: string): string {
  return withQuery("/m/chat", { file: historyFile })
}

/** `key` is a stored canvas's key or a disk path starting with `/`. */
export function canvasHref(key: string): string {
  return withQuery("/m/canvas", { key })
}

/** One attachment's file view; the page reads `kind` and `path`. */
export function fileHref(kind: MobileFileKind, path: string): string {
  return withQuery("/m/file", { kind, path })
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
