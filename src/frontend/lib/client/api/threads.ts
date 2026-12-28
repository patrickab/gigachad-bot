// Agent-thread routes (`backend/routes/threads.py`, contract threads-http-api): the only browser code that knows their paths.
// - Wire shapes live in `lib/domain/threads.ts`; features reach them through the live thread state and the thread hooks
// - Typed by the backend's schema through `apiClient`; images are URLs
// - Engine data (items, history, context usage) is loose JSON in the schema: it is cast to the shapes `lib/domain/threads.ts` derives from harness-bridge's contract
// - A `lib/domain/threads.ts` type narrower than its schema (each names why) is reached by a cast of the typed answer
import type { components } from "../generated/openapi"
import type {
  Checkpoint, CheckpointId, ContextBreakdown, ContextUsage, Harness, ImageRef, Json, ModelRef, OpenSecretRequest,
  OutgoingImage, PendingMessage, SendMode, SkillSummary, TakenBackMessage, ThreadBranches, ThreadCommand, ThreadConfiguration, ThreadDefaults, ThreadId, ThreadImage, ThreadItem, ThreadSearchResult, ThreadSummary, ThreadUsage,
  ToolStatusLine, TranscriptItem, TurnId, UiPart,
} from "@/lib/domain/threads"
import type { PlotFigure } from "@/lib/domain/types"
import type { UsageGranularity, UsageReport, UsageTimeRange } from "@/lib/domain/usageReport"
import { getApiBase } from "../setup"
import { toQuery } from "../urls"
import { apiClient, dataOf } from "../http/request"

export interface ThreadListFilter {
  cwd?: string
  archived?: boolean
  /** Only these threads; one the list does not show is left out of the answer. */
  threadIds?: readonly ThreadId[]
}

/** A new thread; `role` names a role file, absent for a plain coding thread. */
export type NewThread = components["schemas"]["NewThreadBody"]

/** The list routes' query: `archived: false` is left out like an absent filter, so it lists archived and active threads alike. */
function listQuery(filter: ThreadListFilter): { archived?: boolean; cwd?: string; threadId?: string[] } {
  return { archived: filter.archived || undefined, cwd: filter.cwd, threadId: filter.threadIds && [...filter.threadIds] }
}

function threadPath(threadId: ThreadId, rest = ""): string {
  return `/threads/${encodeURIComponent(threadId)}${rest}`
}

/** URL of an image a transcript item refers to, usable as an `<img>` src; the backend serves it as the ref's type. */
export function threadImageUrl(threadId: ThreadId, image: ImageRef): string {
  const path = threadPath(threadId, `/images/${encodeURIComponent(image.id)}${toQuery({ mime: image.mimeType })}`)
  return `${getApiBase()}${path}`
}

/** URL of a small preview of the engine's image at `imageUrl` (`threadImageUrl`), sharp up to 200 CSS px at a phone's density. */
export function threadThumbnailUrl(imageUrl: string): string {
  return `${imageUrl}&thumbnail=true`
}

export function fetchHarnesses(signal?: AbortSignal): Promise<Harness[]> {
  return dataOf(apiClient.GET("/api/threads/harnesses", { signal }))
}

/** The harness, model and thinking a new coding thread in `cwd`, with `agent` if given, starts on when created without a model. */
export function fetchThreadDefaults(cwd: string, agent?: string | null, signal?: AbortSignal): Promise<ThreadDefaults> {
  return dataOf(apiClient.GET("/api/threads/defaults", { params: { query: { cwd, agent } }, signal }))
}

/** What the thread runs on now; rejects with 404 or 400 once its agent was deleted or became invalid. */
export function fetchThreadConfiguration(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadConfiguration> {
  const path = { thread_id: threadId }
  return dataOf(apiClient.GET("/api/threads/{thread_id}/configuration", { params: { path }, signal })) as Promise<ThreadConfiguration>
}

/** The branches a new thread in `cwd` can start from; null when it gets no workspace of its own. */
export function fetchThreadBranches(cwd: string, signal?: AbortSignal): Promise<ThreadBranches | null> {
  return dataOf(apiClient.GET("/api/threads/branches", { params: { query: { cwd } }, signal })) as Promise<ThreadBranches | null>
}

export function fetchThreads(filter: ThreadListFilter = {}, signal?: AbortSignal): Promise<ThreadSummary[]> {
  return dataOf(apiClient.GET("/api/threads", { params: { query: listQuery(filter) }, signal })) as Promise<ThreadSummary[]>
}

/** Start a thread, registered to the current user. */
export function postThread(thread: NewThread): Promise<ThreadSummary> {
  return dataOf(apiClient.POST("/api/threads", { body: thread })) as Promise<ThreadSummary>
}

export function searchThreads(query: string, signal?: AbortSignal): Promise<ThreadSearchResult[]> {
  return dataOf(apiClient.GET("/api/threads/search", { params: { query: { q: query } }, signal })) as Promise<ThreadSearchResult[]>
}

export function fetchThread(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadSummary> {
  return dataOf(apiClient.GET("/api/threads/{thread_id}", { params: { path: { thread_id: threadId } }, signal })) as Promise<ThreadSummary>
}

/** A page of the persisted transcript, oldest first. */
export interface ThreadItemsPage {
  items: TranscriptItem[]
  /** What lies before the page: the `before` of the next older one and the tools used there; null at the thread's start. */
  earlier: { before: string; toolNames: string[] } | null
}

/** Which part of a transcript to read: the newest page, or the one before item `before`; it reaches back to item `since`, or with `whole` to the first. */
export interface ThreadItemsRange {
  before?: string
  since?: string
  whole?: boolean
}

export async function fetchThreadItems(threadId: ThreadId, { signal, ...range }: ThreadItemsRange & { signal?: AbortSignal } = {}): Promise<ThreadItemsPage> {
  const params = { path: { thread_id: threadId }, query: range }
  const { items, earlier } = await dataOf(apiClient.GET("/api/threads/{thread_id}/items", { params, signal }))
  // A backend from before paging answers the whole transcript, without `earlier`
  return { items: items as TranscriptItem[], earlier: earlier ?? null }
}

/** The whole text of a tool output that the items carry shortened. */
export async function fetchToolOutput(threadId: ThreadId, callId: string): Promise<string> {
  const path = { thread_id: threadId, call_id: callId }
  return (await dataOf(apiClient.GET("/api/threads/{thread_id}/tool-outputs/{call_id}", { params: { path } }))).output
}

export interface LegacySessionItems {
  items: ThreadItem[]
  /** False when a line could not be parsed, e.g. a file another process still writes. */
  complete: boolean
}

const BACKEND_API_PREFIX = "/api"

function onApiBase(image: ThreadImage): ThreadImage {
  return { ...image, url: `${getApiBase()}${image.url.slice(BACKEND_API_PREFIX.length)}` }
}

/** Items with their image URLs on `getApiBase()`: the backend answers bare `/api/...` paths, the desktop app's origin differs. */
export function withImagesOnApiBase(items: ThreadItem[]): ThreadItem[] {
  return items.map(item => {
    if (item.kind === "user") return { ...item, images: item.images.map(onApiBase) }
    if (item.kind === "toolCall" && item.result) {
      return { ...item, result: { ...item.result, images: item.result.images.map(onApiBase) } }
    }
    return item
  })
}

/**
 * The active-branch transcript of a Pi or OMP session file that is not a thread (contract legacy-session-transcript).
 *
 * With the items `held` of an earlier read only what follows those that can no longer change is sent: up to the first tool call
 * without a result, which fills in later. The answer is the whole transcript either way.
 */
export async function fetchLegacySessionItems(sessionId: string, signal?: AbortSignal, held: ThreadItem[] = []): Promise<LegacySessionItems> {
  const openCall = held.findIndex((item) => item.kind === "toolCall" && !item.result)
  const settled = openCall === -1 ? held : held.slice(0, openCall)
  const lastSettled = settled.at(-1)
  const params = { path: { session_id: sessionId }, query: lastSettled && { after: lastSettled.itemId } }
  const { items, complete, after } = await dataOf(apiClient.GET("/api/threads/legacy/{session_id}/items", { params, signal }))
  const read = withImagesOnApiBase(items as unknown as ThreadItem[])
  return { items: after ? [...settled, ...read] : read, complete }
}

/** An imported thread's history before the import, read from its original file (contract imported-threads). */
export async function fetchThreadHistory(threadId: ThreadId, signal?: AbortSignal): Promise<LegacySessionItems> {
  const path = { thread_id: threadId }
  const { items, complete } = await dataOf(apiClient.GET("/api/threads/{thread_id}/history", { params: { path }, signal }))
  return { items: withImagesOnApiBase(items as unknown as ThreadItem[]), complete }
}

/** Send a message; one with a `messageKey` can be sent again with it, in mode `prompt` only, without arriving twice. */
export function sendToThread(threadId: ThreadId, text: string, images: OutgoingImage[], mode: SendMode, messageKey?: string): Promise<void> {
  const body = { text, images, mode, message_key: messageKey }
  return dataOf(apiClient.POST("/api/threads/{thread_id}/send", { params: { path: { thread_id: threadId } }, body }))
}

/** A finished `!`/`!!` command; `exitCode` is null when it was killed for its timeout. */
export type ThreadShellRun = components["schemas"]["ShellAnswer"]

/** Run a shell command in the thread's folder, recorded as a UI part; with `context` (`!`) its output goes with the next send. */
export function runThreadShell(threadId: ThreadId, command: string, context: boolean): Promise<ThreadShellRun> {
  const path = { thread_id: threadId }
  return dataOf(apiClient.POST("/api/threads/{thread_id}/shell", { params: { path }, body: { command, context } }))
}

export function interruptThread(threadId: ThreadId): Promise<void> {
  return dataOf(apiClient.POST("/api/threads/{thread_id}/interrupt", { params: { path: { thread_id: threadId } } }))
}

export function putThreadModel(threadId: ThreadId, model: ModelRef): Promise<void> {
  return dataOf(apiClient.PUT("/api/threads/{thread_id}/model", { params: { path: { thread_id: threadId } }, body: { model } }))
}

export function pinThread(threadId: ThreadId, pinned: boolean): Promise<void> {
  return dataOf(apiClient.PUT("/api/threads/{thread_id}/pin", { params: { path: { thread_id: threadId } }, body: { pinned } }))
}

export function renameThread(threadId: ThreadId, title: string): Promise<void> {
  return dataOf(apiClient.PUT("/api/threads/{thread_id}/title", { params: { path: { thread_id: threadId } }, body: { title } }))
}

export function archiveThread(threadId: ThreadId, archived: boolean): Promise<void> {
  return dataOf(apiClient.POST("/api/threads/{thread_id}/archive", { params: { path: { thread_id: threadId } }, body: { archived } }))
}

export function deleteThread(threadId: ThreadId): Promise<void> {
  return dataOf(apiClient.DELETE("/api/threads/{thread_id}", { params: { path: { thread_id: threadId } } }))
}

export async function fetchThreadCommands(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadCommand[]> {
  const path = { thread_id: threadId }
  const commands = await dataOf(apiClient.GET("/api/threads/{thread_id}/commands", { params: { path }, signal }))
  return commands.map((command) => ({ ...command, description: command.description ?? "" }))
}

/** The user's skill library; it belongs to no thread. */
export function fetchSkills(): Promise<SkillSummary[]> {
  return dataOf(apiClient.GET("/api/threads/skills"))
}

export function runThreadCommand(threadId: ThreadId, name: string, args: string): Promise<void> {
  return dataOf(apiClient.POST("/api/threads/{thread_id}/command", { params: { path: { thread_id: threadId } }, body: { name, args } }))
}

export function answerThreadDialog(threadId: ThreadId, dialogId: string, answer: Json): Promise<void> {
  const path = { thread_id: threadId, dialog_id: dialogId }
  return dataOf(apiClient.POST("/api/threads/{thread_id}/dialogs/{dialog_id}", { params: { path }, body: { answer } }))
}

/** The turns the thread can return to, one checkpoint per completed turn, oldest first. */
export function fetchThreadCheckpoints(threadId: ThreadId, signal?: AbortSignal): Promise<Checkpoint[]> {
  return dataOf(apiClient.GET("/api/threads/{thread_id}/checkpoints", { params: { path: { thread_id: threadId } }, signal }))
}

export interface RemoveTurnOptions {
  /** Only answer which turns would go; changes nothing. */
  dryRun?: boolean
  /** Restore the workspace files to before `turn` too (default true). */
  restoreFiles?: boolean
}

/**
 * Remove `turn` and every later turn; answers them, oldest first. The engine emits no item removal, so after a
 * non-dry run the caller re-reads the items. 409 while a turn runs.
 */
export async function removeThreadTurn(threadId: ThreadId, turn: TurnId, { dryRun = false, restoreFiles = true }: RemoveTurnOptions = {}): Promise<TurnId[]> {
  const path = { thread_id: threadId }
  const body = { turn, dryRun, restoreFiles }
  const { droppedTurns } = await dataOf(apiClient.POST("/api/threads/{thread_id}/remove-turn", { params: { path }, body }))
  return droppedTurns
}

/** The messages waiting for delivery, oldest first; 409 when the harness has neither steer nor queue. */
export function fetchThreadPending(threadId: ThreadId, signal?: AbortSignal): Promise<PendingMessage[]> {
  return dataOf(apiClient.GET("/api/threads/{thread_id}/pending", { params: { path: { thread_id: threadId } }, signal }))
}

/** Take a waiting message off the queue and answer its content; 409 once the agent is taking it, 404 once it is gone. */
export function takeBackThreadMessage(threadId: ThreadId, messageId: string): Promise<TakenBackMessage> {
  const path = { thread_id: threadId, message_id: messageId }
  return dataOf(apiClient.POST("/api/threads/{thread_id}/pending/{message_id}/take-back", { params: { path } }))
}

/** Give a waiting follow-up to the running turn; refused as `takeBackThreadMessage`. */
export function steerThreadMessage(threadId: ThreadId, messageId: string): Promise<void> {
  const path = { thread_id: threadId, message_id: messageId }
  return dataOf(apiClient.POST("/api/threads/{thread_id}/pending/{message_id}/steer", { params: { path } }))
}

/** Where the thread's context tokens go; 409 when the harness cannot tell. */
export function fetchThreadContextBreakdown(threadId: ThreadId, signal?: AbortSignal): Promise<ContextBreakdown> {
  return dataOf(apiClient.GET("/api/threads/{thread_id}/context-breakdown", { params: { path: { thread_id: threadId } }, signal }))
}

/** The tool-server status lines set now on the thread. */
export async function fetchThreadToolStatus(threadId: ThreadId, signal?: AbortSignal): Promise<ToolStatusLine[]> {
  const path = { thread_id: threadId }
  const { lines } = await dataOf(apiClient.GET("/api/threads/{thread_id}/tool-status", { params: { path }, signal }))
  if (!Array.isArray(lines)) throw new Error(`${threadPath(threadId, "/tool-status")} answered without a lines list`)
  return lines
}

/** A new thread holding the transcript up to the checkpoint, registered to the current user. */
export function forkThread(threadId: ThreadId, checkpointId: CheckpointId): Promise<ThreadSummary> {
  const path = { thread_id: threadId }
  return dataOf(apiClient.POST("/api/threads/{thread_id}/fork", { params: { path }, body: { checkpointId } })) as Promise<ThreadSummary>
}

/** A hidden fork of the thread at its latest checkpoint, for a `/btw` side question; thread lists never show it. */
export function postSideQuestion(threadId: ThreadId): Promise<ThreadSummary> {
  const path = { thread_id: threadId }
  return dataOf(apiClient.POST("/api/threads/{thread_id}/side-questions", { params: { path } })) as Promise<ThreadSummary>
}

/** The thread's side-question forks, oldest first. */
export function fetchSideQuestions(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadSummary[]> {
  const path = { thread_id: threadId }
  return dataOf(apiClient.GET("/api/threads/{thread_id}/side-questions", { params: { path }, signal })) as Promise<ThreadSummary[]>
}

/** The usage dashboard's report; `refresh` makes the backend read changed session files first instead of serving its last refresh. */
export async function fetchUsageReport(
  range: UsageTimeRange,
  granularity: UsageGranularity,
  { refresh = false, signal }: { refresh?: boolean, signal?: AbortSignal } = {},
): Promise<UsageReport> {
  const query = { range, granularity, refresh }
  return await dataOf(apiClient.GET("/api/threads/usage/report", { params: { query }, signal })) as unknown as UsageReport
}

export async function fetchThreadContextUsage(threadId: ThreadId, signal?: AbortSignal): Promise<ContextUsage> {
  const path = { thread_id: threadId }
  return await dataOf(apiClient.GET("/api/threads/{thread_id}/context-usage", { params: { path }, signal })) as ContextUsage
}

/** The thread's open secret requests, oldest first. */
export async function fetchThreadSecrets(threadId: ThreadId, signal?: AbortSignal): Promise<OpenSecretRequest[]> {
  const path = { thread_id: threadId }
  const { requests } = await dataOf(apiClient.GET("/api/threads/{thread_id}/secrets", { params: { path }, signal }))
  return requests
}

const SECRET_REFERENCE_PREFIXES = ["bw://", "op://"]

/** Answer with a `bw://` or `op://` reference (resolved by the backend), else with the literal value; a refused answer throws its 422 message. */
export function answerThreadSecret(threadId: ThreadId, requestId: string, answer: string): Promise<void> {
  const isReference = SECRET_REFERENCE_PREFIXES.some((prefix) => answer.startsWith(prefix))
  const body = isReference ? { reference: answer } : { value: answer }
  const path = { thread_id: threadId, request_id: requestId }
  return dataOf(apiClient.POST("/api/threads/{thread_id}/secrets/{request_id}", { params: { path }, body }))
}

export function declineThreadSecret(threadId: ThreadId, requestId: string): Promise<void> {
  const path = { thread_id: threadId, request_id: requestId }
  return dataOf(apiClient.POST("/api/threads/{thread_id}/secrets/{request_id}", { params: { path }, body: { decline: true } }))
}

/** The thread's UI-only tool output, oldest first. */
export async function fetchThreadUiParts(threadId: ThreadId, signal?: AbortSignal): Promise<UiPart[]> {
  const path = { thread_id: threadId }
  const { parts } = await dataOf(apiClient.GET("/api/threads/{thread_id}/ui-parts", { params: { path }, signal }))
  if (!Array.isArray(parts)) throw new Error(`${threadPath(threadId, "/ui-parts")} answered without a parts list`)
  return parts as UiPart[]
}

export function fetchThreadUsage(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadUsage> {
  const path = { thread_id: threadId }
  return dataOf(apiClient.GET("/api/threads/{thread_id}/usage", { params: { path }, signal })) as Promise<ThreadUsage>
}

/** Hand a script error of a shown widget to the thread's agent, with the next message. */
export async function reportWidgetError(threadId: string, widget: string, message: string): Promise<void> {
  const path = { thread_id: threadId, widget_id: widget }
  await dataOf(apiClient.POST("/api/threads/{thread_id}/widgets/{widget_id}/errors", { params: { path }, body: { message } }))
}

/** The figure of a plot the thread's agent showed, by the id of its part. */
export function fetchThreadPlot(threadId: ThreadId, callId: string): Promise<PlotFigure> {
  const path = { thread_id: threadId, call_id: callId }
  return dataOf(apiClient.GET("/api/threads/{thread_id}/plots/{call_id}", { params: { path } })) as Promise<PlotFigure>
}
