// Calls of the workbench, where a document is edited beside its agent chat: prepare and create documents, store pictures, open chats.
import type { components } from "../generated/openapi"
import { apiClient, dataOf, fileForm } from "../http/request"
import type { StoredImage } from "@/lib/domain/latex"
import type { ModelRef, ThreadSummary } from "@/lib/domain/threads"

export interface PreparedWorkbench {
  /** The file's absolute path on disk. */
  path: string
}

/** Get the workbench file *path* ready: a stored document moves to disk first, its new path comes back. */
export function prepareWorkbench(path: string): Promise<PreparedWorkbench> {
  return dataOf(apiClient.POST("/api/workbench/prepare", { body: { path } }))
}

/**
 * Create workbench document *name* (`.tex` or `.md`) of project *slug* on disk, listed in its files. Resolves to its path.
 *
 * - *template* names a LaTeX template set: the document becomes a presentation folder `<stem>/main.tex` with the theme beside it
 */
export async function createWorkbenchDocument(slug: string, name: string, template?: string): Promise<string> {
  const body = { slug, name, ...(template ? { template } : {}) }
  return (await dataOf(apiClient.POST("/api/workbench/create", { body }))).path
}

/** Store a pasted PNG in the image folder next to the workbench file at absolute *path*, resolving to it, its placeholder path and the line to insert. */
export function storeWorkbenchImage(path: string, image: Blob): Promise<StoredImage> {
  // The schema types the file part as a string: the serializer sends the form in place of the body
  const bodySerializer = () => fileForm(image, "image.png")
  return dataOf(apiClient.POST("/api/workbench/image", { params: { query: { path } }, body: { file: "" }, bodySerializer }))
}

/** Store the saved plot *plot* as a still image next to the workbench file at *path*: a PDF for LaTeX, a PNG for Markdown. */
export function storeWorkbenchPlot(path: string, plot: string): Promise<StoredImage> {
  return dataOf(apiClient.POST("/api/workbench/plot", { body: { path, plot } }))
}

/** Store a diagram's drawing as PDF next to the LaTeX file at *path*, its file named after *name*. */
export function storeWorkbenchDiagram(path: string, name: string, drawing: { svg: string; width: number; height: number }): Promise<StoredImage> {
  return dataOf(apiClient.POST("/api/workbench/diagram", { body: { path, name, ...drawing } }))
}

/** What a workbench chat is about, from its path: the system prompt and folder follow it. */
export type WorkbenchChatKind = "latex" | "markdown" | "pdf" | "canvas" | "notebook"

/**
 * The threads of one file's chat, first linked first; `active` is null before the first one.
 * `moved` are those not told yet that the file was renamed: tell them the new path, then call `markWorkbenchChatInformed`.
 */
export interface WorkbenchChatLink {
  active: string | null
  sessionIds: string[]
  moved: string[]
}

/** A PDF chat's extracted text: `ready` at an absolute path, `pending` while it is extracted, or `failed` when it could not be. */
export type WorkbenchPdfText = { state: "ready"; path: string } | { state: "pending" } | { state: "failed" }

/** An opened workbench chat: its thread, the file's link, its kind, folder, for a PDF its text and for LaTeX the absolute folder of the template sets. */
export interface OpenedWorkbenchChat {
  thread: ThreadSummary
  link: WorkbenchChatLink
  kind: WorkbenchChatKind
  cwd: string
  pdfText: WorkbenchPdfText | null
  templates: string | null
}

type ChatLinkResponse = components["schemas"]["LinkedSession"]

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
  const body = { path, thread_id: threadId ?? null, new: fresh, model: model ?? null }
  const opened = await dataOf(apiClient.POST("/api/workbench/chat", { body }))
  const pdf = opened.pdf_text
  const pdfText: WorkbenchPdfText | null = !pdf ? null : pdf.state === "ready" && pdf.path ? { state: "ready", path: pdf.path } : { state: pdf.state === "failed" ? "failed" : "pending" }
  const templates = opened.templates ?? null
  return { thread: opened.thread, link: toChatLink(opened.link), kind: opened.kind, cwd: opened.cwd, pdfText, templates }
}

/** The file's chat link and its linked unarchived threads the user owns and the engine still has, in link order. */
export async function fetchWorkbenchChats(path: string): Promise<{ link: WorkbenchChatLink; threads: ThreadSummary[] }> {
  const listed = await dataOf(apiClient.GET("/api/workbench/chats", { params: { query: { path } } }))
  return { link: toChatLink(listed.link), threads: listed.threads }
}

/** Thread *threadId* was told where the file at *path* is now, so it leaves the link's `moved`. Resolves to the link. */
export async function markWorkbenchChatInformed(path: string, threadId: string): Promise<WorkbenchChatLink> {
  const body = { path, thread_id: threadId }
  return toChatLink(await dataOf(apiClient.POST("/api/workbench/chat/informed", { body })))
}
