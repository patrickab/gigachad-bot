// Calls to the agent-thread routes: start, list and read conversations with coding agents, and send and steer their messages.
// The schema leaves the engine's data in the answers (items, context usage) untyped, so those are cast unchecked.
import type { components } from "../generated/openapi"
import type {
  ContextBreakdown, ContextUsage, Harness, ImageRef, Json, ModelRef, OpenSecretRequest, PasskeyApprovalAnswer,
  Briefing, OutgoingImage, PendingMessage, SendMode, SessionDecision, SessionLog, SkillSummary, TakenBackMessage, ThreadBranches, ThreadCommand, ThreadConfiguration, ThreadDefaults, ThreadId, ThreadImage, ThreadItem, ThreadSearchResult, ThreadSummary, ThreadUsage,
  ToolStatusLine, TranscriptItem, TurnId, UiPart,
} from "@/lib/domain/threads"
import type { PlotFigure } from "@/lib/domain/types"
import type { UsageGranularity, UsageReport, UsageTimeRange } from "@/lib/domain/usageReport"
import { getApiBase } from "../setup"
import { toQuery } from "../urls"
import { apiClient, dataOf } from "../http/request"

/** A new coding thread. */
export type NewThread = components["schemas"]["NewThreadBody"]

function threadPath(threadId: ThreadId, rest = ""): string {
  return `/threads/${encodeURIComponent(threadId)}${rest}`
}

const threadKey = (threadId: ThreadId) => ({ thread_id: threadId })
const threadParams = (threadId: ThreadId) => ({ path: threadKey(threadId) })

/** URL of an image a transcript item refers to, usable as an `<img>` src. */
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
export function fetchThreadDefaults(cwd: string, agent?: string | null): Promise<ThreadDefaults> {
  return dataOf(apiClient.GET("/api/threads/defaults", { params: { query: { cwd, agent } } }))
}

/** What the thread runs on now; rejects with ApiError 404 or 400 once its agent was deleted or became invalid. */
export function fetchThreadConfiguration(threadId: ThreadId): Promise<ThreadConfiguration> {
  return dataOf(apiClient.GET("/api/threads/{thread_id}/configuration", { params: threadParams(threadId) }))
}

/** The branches a new thread in `cwd` can start from; null when it gets no workspace of its own. */
export function fetchThreadBranches(cwd: string): Promise<ThreadBranches | null> {
  return dataOf(apiClient.GET("/api/threads/branches", { params: { query: { cwd } } }))
}

/** Every listed thread, or only `threadIds`; one the list does not show is left out of the answer. */
export function fetchThreads(threadIds?: ThreadId[], signal?: AbortSignal): Promise<ThreadSummary[]> {
  return dataOf(apiClient.GET("/api/threads", { params: { query: { threadId: threadIds } }, signal }))
}

export function postThread(thread: NewThread): Promise<ThreadSummary> {
  return dataOf(apiClient.POST("/api/threads", { body: thread }))
}

export function searchThreads(query: string, signal?: AbortSignal): Promise<ThreadSearchResult[]> {
  return dataOf(apiClient.GET("/api/threads/search", { params: { query: { q: query } }, signal }))
}

export function fetchThread(threadId: ThreadId): Promise<ThreadSummary> {
  return dataOf(apiClient.GET("/api/threads/{thread_id}", { params: threadParams(threadId) }))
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
  const params = { ...threadParams(threadId), query: range }
  const { items, earlier } = await dataOf(apiClient.GET("/api/threads/{thread_id}/items", { params, signal }))
  // A backend from before paging answers the whole transcript, without `earlier`
  return { items: items as TranscriptItem[], earlier: earlier ?? null }
}

/** The whole text of a tool output that the items carry shortened. */
export async function fetchToolOutput(threadId: ThreadId, callId: string): Promise<string> {
  const path = { ...threadKey(threadId), call_id: callId }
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

/** The items with image URLs that load in the desktop app too, whose origin is not the backend's. */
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
 * The whole transcript of a Pi or OMP session file that is not a thread.
 * `held`, the items of an earlier read, saves sending those that can no longer change.
 */
export async function fetchLegacySessionItems(sessionId: string, held: ThreadItem[] = []): Promise<LegacySessionItems> {
  // From the first tool call without a result on, items still change
  const openCall = held.findIndex((item) => item.kind === "toolCall" && !item.result)
  const settled = openCall === -1 ? held : held.slice(0, openCall)
  const lastSettled = settled.at(-1)
  const params = { path: { session_id: sessionId }, query: lastSettled && { after: lastSettled.itemId } }
  const { items, complete, after } = await dataOf(apiClient.GET("/api/threads/legacy/{session_id}/items", { params }))
  const read = withImagesOnApiBase(items as unknown as ThreadItem[])
  return { items: after ? [...settled, ...read] : read, complete }
}

/** An imported thread's history before the import, read from its original file. */
export async function fetchThreadHistory(threadId: ThreadId, signal?: AbortSignal): Promise<LegacySessionItems> {
  const params = threadParams(threadId)
  const { items, complete } = await dataOf(apiClient.GET("/api/threads/{thread_id}/history", { params, signal }))
  return { items: withImagesOnApiBase(items as unknown as ThreadItem[]), complete }
}

/** Send a message; one with a `messageKey` can be sent again with it, in mode `prompt` only, without arriving twice. */
export function sendToThread(threadId: ThreadId, text: string, images: OutgoingImage[], mode: SendMode, messageKey?: string): Promise<void> {
  const body = { text, images, mode, message_key: messageKey }
  return dataOf(apiClient.POST("/api/threads/{thread_id}/send", { params: threadParams(threadId), body }))
}

/** A finished `!`/`!!` command; `exitCode` is null when it was killed for its timeout. */
export type ThreadShellRun = components["schemas"]["ShellAnswer"]

/** Run a shell command in the thread's folder; with `context` its output goes to the agent with the next message. */
export function runThreadShell(threadId: ThreadId, command: string, context: boolean): Promise<ThreadShellRun> {
  return dataOf(apiClient.POST("/api/threads/{thread_id}/shell", { params: threadParams(threadId), body: { command, context } }))
}

export function interruptThread(threadId: ThreadId): Promise<void> {
  return dataOf(apiClient.POST("/api/threads/{thread_id}/interrupt", { params: threadParams(threadId) }))
}

export function putThreadModel(threadId: ThreadId, model: ModelRef): Promise<void> {
  return dataOf(apiClient.PUT("/api/threads/{thread_id}/model", { params: threadParams(threadId), body: { model } }))
}

export function pinThread(threadId: ThreadId, pinned: boolean): Promise<void> {
  return dataOf(apiClient.PUT("/api/threads/{thread_id}/pin", { params: threadParams(threadId), body: { pinned } }))
}

export function renameThread(threadId: ThreadId, title: string): Promise<void> {
  return dataOf(apiClient.PUT("/api/threads/{thread_id}/title", { params: threadParams(threadId), body: { title } }))
}

export function archiveThread(threadId: ThreadId, archived: boolean): Promise<void> {
  return dataOf(apiClient.POST("/api/threads/{thread_id}/archive", { params: threadParams(threadId), body: { archived } }))
}

export function deleteThread(threadId: ThreadId): Promise<void> {
  return dataOf(apiClient.DELETE("/api/threads/{thread_id}", { params: threadParams(threadId) }))
}

export async function fetchThreadCommands(threadId: ThreadId): Promise<ThreadCommand[]> {
  const commands = await dataOf(apiClient.GET("/api/threads/{thread_id}/commands", { params: threadParams(threadId) }))
  return commands.map((command) => ({ ...command, description: command.description ?? "" }))
}

/** The user's skill library; it belongs to no thread. */
export function fetchSkills(): Promise<SkillSummary[]> {
  return dataOf(apiClient.GET("/api/threads/skills"))
}

export function runThreadCommand(threadId: ThreadId, name: string, args: string): Promise<void> {
  return dataOf(apiClient.POST("/api/threads/{thread_id}/command", { params: threadParams(threadId), body: { name, args } }))
}

export function answerThreadDialog(threadId: ThreadId, dialogId: string, answer: Json): Promise<void> {
  const path = { ...threadKey(threadId), dialog_id: dialogId }
  return dataOf(apiClient.POST("/api/threads/{thread_id}/dialogs/{dialog_id}", { params: { path }, body: { answer } }))
}

export interface RemoveTurnOptions {
  /** Restore the workspace files to before `turn` too (default true). */
  restoreFiles?: boolean
}

/**
 * Remove `turn` and every later turn; answers them, oldest first. Rejects with ApiError 409 while a turn runs.
 * No event announces the removed items: read the items again afterwards.
 */
export async function removeThreadTurn(threadId: ThreadId, turn: TurnId, { restoreFiles = true }: RemoveTurnOptions = {}): Promise<TurnId[]> {
  const body = { turn, restoreFiles }
  const { droppedTurns } = await dataOf(apiClient.POST("/api/threads/{thread_id}/remove-turn", { params: threadParams(threadId), body }))
  return droppedTurns
}

/** The messages waiting for delivery, oldest first; rejects with ApiError 409 when the harness has neither steer nor queue. */
export function fetchThreadPending(threadId: ThreadId): Promise<PendingMessage[]> {
  return dataOf(apiClient.GET("/api/threads/{thread_id}/pending", { params: threadParams(threadId) }))
}

/** Take a waiting message off the queue and answer its content; rejects with ApiError 409 once the agent is taking it, 404 once it is gone. */
export function takeBackThreadMessage(threadId: ThreadId, messageId: string): Promise<TakenBackMessage> {
  const path = { ...threadKey(threadId), message_id: messageId }
  return dataOf(apiClient.POST("/api/threads/{thread_id}/pending/{message_id}/take-back", { params: { path } }))
}

/** Give a waiting follow-up to the running turn; refused as `takeBackThreadMessage`. */
export function steerThreadMessage(threadId: ThreadId, messageId: string): Promise<void> {
  const path = { ...threadKey(threadId), message_id: messageId }
  return dataOf(apiClient.POST("/api/threads/{thread_id}/pending/{message_id}/steer", { params: { path } }))
}

/** Where the thread's context tokens go; rejects with ApiError 409 when the harness cannot tell. */
export function fetchThreadContextBreakdown(threadId: ThreadId, signal?: AbortSignal): Promise<ContextBreakdown> {
  return dataOf(apiClient.GET("/api/threads/{thread_id}/context-breakdown", { params: threadParams(threadId), signal }))
}

/** The tool-server status lines set now on the thread. */
export async function fetchThreadToolStatus(threadId: ThreadId): Promise<ToolStatusLine[]> {
  const { lines } = await dataOf(apiClient.GET("/api/threads/{thread_id}/tool-status", { params: threadParams(threadId) }))
  return lines
}

/** A hidden fork of the thread at its latest checkpoint, for a `/btw` side question; thread lists never show it. */
export function postSideQuestion(threadId: ThreadId): Promise<ThreadSummary> {
  return dataOf(apiClient.POST("/api/threads/{thread_id}/side-questions", { params: threadParams(threadId) }))
}

/** The thread's side-question forks, oldest first. */
export function fetchSideQuestions(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadSummary[]> {
  return dataOf(apiClient.GET("/api/threads/{thread_id}/side-questions", { params: threadParams(threadId), signal }))
}

/** The usage dashboard's report; `refresh` counts sessions that changed since the last refresh too. */
export async function fetchUsageReport(
  range: UsageTimeRange,
  granularity: UsageGranularity,
  { refresh = false, signal }: { refresh?: boolean, signal?: AbortSignal } = {},
): Promise<UsageReport> {
  const query = { range, granularity, refresh }
  return await dataOf(apiClient.GET("/api/threads/usage/report", { params: { query }, signal })) as unknown as UsageReport
}

export async function fetchThreadContextUsage(threadId: ThreadId): Promise<ContextUsage> {
  return await dataOf(apiClient.GET("/api/threads/{thread_id}/context-usage", { params: threadParams(threadId) })) as ContextUsage
}

/** The thread's open secret requests, oldest first. */
export async function fetchThreadSecrets(threadId: ThreadId): Promise<OpenSecretRequest[]> {
  const { requests } = await dataOf(apiClient.GET("/api/threads/{thread_id}/secrets", { params: threadParams(threadId) }))
  return requests
}

const SECRET_REFERENCE_PREFIXES = ["bw://", "op://"]

/** Answer with a `bw://` or `op://` reference, which the backend resolves, or the literal value; rejects with ApiError 422 and the reason when refused. */
export function answerThreadSecret(threadId: ThreadId, requestId: string, answer: string): Promise<void> {
  const isReference = SECRET_REFERENCE_PREFIXES.some((prefix) => answer.startsWith(prefix))
  const body = isReference ? { reference: answer } : { value: answer }
  const path = { ...threadKey(threadId), request_id: requestId }
  return dataOf(apiClient.POST("/api/threads/{thread_id}/secrets/{request_id}", { params: { path }, body }))
}

/** Approve a passkey request; rejects with ApiError 422 and the reason when the vault cannot be used now. */
export function approveThreadPasskey(threadId: ThreadId, requestId: string, approval: PasskeyApprovalAnswer): Promise<void> {
  const path = { ...threadKey(threadId), request_id: requestId }
  return dataOf(apiClient.POST("/api/threads/{thread_id}/secrets/{request_id}", { params: { path }, body: { approval } }))
}

export function declineThreadSecret(threadId: ThreadId, requestId: string): Promise<void> {
  const path = { ...threadKey(threadId), request_id: requestId }
  return dataOf(apiClient.POST("/api/threads/{thread_id}/secrets/{request_id}", { params: { path }, body: { decline: true } }))
}

/** The thread's UI-only tool output, oldest first. */
export async function fetchThreadUiParts(threadId: ThreadId): Promise<UiPart[]> {
  const { parts } = await dataOf(apiClient.GET("/api/threads/{thread_id}/ui-parts", { params: threadParams(threadId) }))
  return parts as UiPart[]
}

/** The briefing of each session that has a report, by thread id. */
export async function fetchBriefings(signal?: AbortSignal): Promise<Record<ThreadId, Briefing>> {
  const { briefings } = await dataOf(apiClient.GET("/api/threads/briefings", { signal }))
  return briefings
}

export function fetchSessionLog(threadId: ThreadId, signal?: AbortSignal): Promise<SessionLog> {
  return dataOf(apiClient.GET("/api/threads/{thread_id}/log", { params: threadParams(threadId), signal }))
}

/** The user has read the reports up to the one made at `until`. */
export async function markReportsSeen(threadId: ThreadId, until: string): Promise<void> {
  await dataOf(apiClient.POST("/api/threads/{thread_id}/log/seen", { params: threadParams(threadId), body: { until } }))
}

/** Close an open decision without an answer; another question asked under its code meanwhile stays open. */
export async function rejectDecision(threadId: ThreadId, { code, askedAt }: Pick<SessionDecision, "code" | "askedAt">): Promise<void> {
  await dataOf(apiClient.POST("/api/threads/{thread_id}/log/reject", { params: threadParams(threadId), body: { code, askedAt } }))
}

export function fetchThreadUsage(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadUsage> {
  return dataOf(apiClient.GET("/api/threads/{thread_id}/usage", { params: threadParams(threadId), signal }))
}

/** Hand a script error of a shown widget to the thread's agent with the next message. */
export async function reportWidgetError(threadId: string, widget: string, message: string): Promise<void> {
  const path = { ...threadKey(threadId), widget_id: widget }
  await dataOf(apiClient.POST("/api/threads/{thread_id}/widgets/{widget_id}/errors", { params: { path }, body: { message } }))
}

/** The figure of a plot the thread's agent showed, by the id of its part. */
export function fetchThreadPlot(threadId: ThreadId, callId: string): Promise<PlotFigure> {
  const path = { ...threadKey(threadId), call_id: callId }
  return dataOf(apiClient.GET("/api/threads/{thread_id}/plots/{call_id}", { params: { path } })) as Promise<PlotFigure>
}
