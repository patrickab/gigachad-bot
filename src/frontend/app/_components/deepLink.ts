// The `?open=` address parameter: which chat or workspace item a link asks the app to show at startup.
// - The payload is base64url JSON; who writes links to a claimed app builds it (`factory/preview_seed.py`)
// - A missing, empty or non-string required field opens nothing
// - AppShell opens the target once and drops the parameter from the address
import { threadItem, type WorkspaceItem } from "@/contexts/TabContext"
import { factoryItem } from "@/features/factory/items"

/** What `?open=` asks the shell to show at startup. */
type DeepLinkTarget =
  | { kind: "chat"; historyFile: string }
  | { kind: "item"; item: WorkspaceItem }

const OPEN_PARAM = "open"

/** Kinds whose item is the file at the payload's `path`, in the payload's project. */
const FILE_KINDS = ["canvas", "document", "architecture", "workbench"] as const

function decodeBase64Url(value: string): string {
  // URLSearchParams turns a literal "+" of plain base64 into a space, so accept both alphabets.
  const base64 = value.replace(/ /g, "+").replace(/-/g, "+").replace(/_/g, "/")
  const bytes = Uint8Array.from(atob(base64.padEnd(Math.ceil(base64.length / 4) * 4, "=")), (char) => char.charCodeAt(0))
  return new TextDecoder("utf-8", { fatal: true }).decode(bytes)
}

function isFilledString(value: unknown): value is string {
  return typeof value === "string" && value !== ""
}

function itemOfPayload(payload: Record<string, unknown>): WorkspaceItem | null {
  const { kind, path, cwd, thread_id: threadId, project_slug: projectSlug = null } = payload
  if (projectSlug !== null && typeof projectSlug !== "string") return null
  if (kind === "thread") return isFilledString(threadId) && isFilledString(cwd) ? threadItem({ threadId, cwd }, projectSlug) : null
  if (!isFilledString(path)) return null
  if (kind === "diff") return { kind, path, projectSlug: null }
  if (kind === "factory") return factoryItem(path)
  const fileKind = FILE_KINDS.find((candidate) => candidate === kind)
  return fileKind ? { kind: fileKind, path, projectSlug } : null
}

function targetOf(payload: unknown): DeepLinkTarget | null {
  if (typeof payload !== "object" || payload === null) return null
  const fields = payload as Record<string, unknown>
  if (fields.kind === "chat") {
    return isFilledString(fields.history_file) ? { kind: "chat", historyFile: fields.history_file } : null
  }
  const item = itemOfPayload(fields)
  return item && { kind: "item", item }
}

/** Parse the `open` query parameter (base64url JSON); null when absent or malformed. */
export function parseOpenParam(search: string): DeepLinkTarget | null {
  const encoded = new URLSearchParams(search).get(OPEN_PARAM)
  if (!encoded) return null
  try {
    return targetOf(JSON.parse(decodeBase64Url(encoded)))
  } catch {
    return null
  }
}

/** `url`'s path, query and hash without the `open` parameter. */
export function withoutOpenParam(url: URL): string {
  const params = new URLSearchParams(url.search)
  params.delete(OPEN_PARAM)
  const query = params.toString()
  return `${url.pathname}${query ? `?${query}` : ""}${url.hash}`
}
