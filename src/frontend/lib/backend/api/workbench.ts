// Workbench preparation, chat and image routes (`backend/routes/workbench.py`, contract workbench-chat).
// - A workbench chat is an agent thread of role `workbench-<kind>`; the link's ids are thread ids, its wire keys keep their session names
// - Opening a chat also reads whether its thread already holds a user message (items, plus an imported thread's history): the lead depends on it
import { toQuery } from "../urls"
import { fileForm, post, request } from "./http"
import { fetchThreadHistory, fetchThreadItems } from "./threads"
import type { StoredImage } from "@/lib/domain/latex"
import type { ModelRef, ThreadSummary } from "@/lib/domain/threads"

/** What `prepareWorkbench` resolves: the file's absolute disk path. The response's `kind` is not read, the client derives it from the path. */
export interface PreparedWorkbench {
  path: string
}

/** Get the workbench file *path* ready: a stored document moves to disk first, its new path comes back. */
export function prepareWorkbench(path: string): Promise<PreparedWorkbench> {
  return post<PreparedWorkbench>("/workbench/prepare", { path })
}

/**
 * Create workbench document *name* (`.tex` or `.md`) of project *slug* on disk, listed in its files. Resolves to its path.
 *
 * - *template* names a LaTeX template set: the document becomes a presentation folder `<stem>/main.tex` with the theme beside it
 */
export async function createWorkbenchDocument(slug: string, name: string, template?: string): Promise<string> {
  return (await post<{ path: string }>("/workbench/create", { slug, name, ...(template ? { template } : {}) })).path
}

/** Store a pasted PNG in the image folder next to the workbench file at absolute *path*, resolving to it, its placeholder path and the line to insert. */
export function storeWorkbenchImage(path: string, image: Blob): Promise<StoredImage> {
  return request<StoredImage>(`/workbench/image${toQuery({ path })}`, { method: "POST", body: fileForm(image, "image.png") })
}

/** What a workbench chat is about, from its path: the system prompt and folder follow it. */
export type WorkbenchChatKind = "latex" | "markdown" | "pdf" | "canvas" | "notebook"

/**
 * The threads of one file's chat (`workbench/chats.json`, G4): `active` is null before the first one, `sessionIds` lists every one, first linked first.
 *
 * - `moved` are threads the file moved away from (a rename): each is told the new path once, then `markWorkbenchChatInformed`
 */
export interface WorkbenchChatLink {
  active: string | null
  sessionIds: string[]
  moved: string[]
}

/** A PDF chat's extracted text: `ready` at an absolute path its first message names (`Text: <path>`, G3), or `pending` while it is extracted. */
export type WorkbenchPdfText = { state: "ready"; path: string } | { state: "pending" }

/** An opened workbench chat: its thread, the file's link, its kind, folder, for a PDF its text and for LaTeX the absolute folder of the template sets. */
export interface OpenedWorkbenchChat {
  thread: ThreadSummary
  /** The thread holds a user message, so it already got the lead naming the file. */
  hasUserMessage: boolean
  link: WorkbenchChatLink
  kind: WorkbenchChatKind
  cwd: string
  pdfText: WorkbenchPdfText | null
  templates: string | null
}

interface ChatLinkResponse {
  session_id: string | null
  session_ids: string[]
  moved: string[]
}

function toChatLink(linked: ChatLinkResponse): WorkbenchChatLink {
  return { active: linked.session_id, sessionIds: linked.session_ids, moved: linked.moved }
}

/**
 * Open the chat of *path* (an absolute file, LaTeX project folder or notebook, or a stored canvas key) and make it the file's active one.
 *
 * - *threadId* resumes that thread, *new* starts one, otherwise the active thread resumes (a new one without)
 * - *model* applies to a new thread only (none: the role's defaults), a resumed one keeps its own
 */
export async function openWorkbenchChat({ path, threadId, new: fresh = false, model }: { path: string; threadId?: string; new?: boolean; model?: ModelRef | null }): Promise<OpenedWorkbenchChat> {
  const opened = await post<{ thread: ThreadSummary; link: ChatLinkResponse; kind: WorkbenchChatKind; cwd: string; pdf_text: { state: "ready" | "pending"; path: string | null } | null; templates: string | null }>(
    "/workbench/chat",
    { path, thread_id: threadId ?? null, new: fresh, model: model ?? null },
  )
  const pdf = opened.pdf_text
  const pdfText: WorkbenchPdfText | null = !pdf ? null : pdf.state === "ready" && pdf.path ? { state: "ready", path: pdf.path } : { state: "pending" }
  const hasUserMessage = await threadHasUserMessage(opened.thread)
  return { thread: opened.thread, hasUserMessage, link: toChatLink(opened.link), kind: opened.kind, cwd: opened.cwd, pdfText, templates: opened.templates }
}

/** Whether *thread* holds a user message: in its items, or for a thread imported from a Pi session in the history before the import. */
async function threadHasUserMessage(thread: ThreadSummary): Promise<boolean> {
  const items = await fetchThreadItems(thread.threadId)
  if (items.some((item) => item.type === "user")) return true
  if (!thread.imported) return false
  const history = await fetchThreadHistory(thread.threadId)
  return history.items.some((item) => item.kind === "user")
}

/** The file's chat link and its linked unarchived threads the user owns and the engine still has, in link order. */
export async function fetchWorkbenchChats(path: string): Promise<{ link: WorkbenchChatLink; threads: ThreadSummary[] }> {
  const listed = await request<{ link: ChatLinkResponse; threads: ThreadSummary[] }>(`/workbench/chats${toQuery({ path })}`)
  return { link: toChatLink(listed.link), threads: listed.threads }
}

/** Thread *threadId* was told where the file at *path* is now, so it leaves the link's `moved`. Resolves to the link. */
export async function markWorkbenchChatInformed(path: string, threadId: string): Promise<WorkbenchChatLink> {
  return toChatLink(await post<ChatLinkResponse>("/workbench/chat/informed", { path, thread_id: threadId }))
}
