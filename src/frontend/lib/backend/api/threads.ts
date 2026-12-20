// Agent-thread routes (`backend/routes/threads.py`, contract threads-http-api): the only browser code that knows their paths.
// Wire shapes live in `lib/domain/threads.ts`; features reach these functions through `features/threads`, never directly.
import type {
  Checkpoint, CheckpointId, ContextUsage, Harness, HarnessUsage, ImageRef, ImportableSession, Json, ModelRef, OpenSecretRequest, OutgoingImage, SendMode,
  ThreadCommand, ThreadId, ThreadImage, ThreadItem, ThreadSearchResult, ThreadSummary, ThreadUsage, TranscriptItem, UiPart,
} from "@/lib/domain/threads"
import { getApiBase } from "../config"
import { toQuery } from "../urls"
import { jsonInit, post, request, requestVoid } from "./http"

export interface ThreadListFilter {
  cwd?: string
  archived?: boolean
}

export interface NewThread {
  cwd: string
  model: ModelRef
  /** A role file name; omitted for a plain coding thread. */
  role?: string
  title?: string
}

function threadPath(threadId: ThreadId, rest = ""): string {
  return `/threads/${encodeURIComponent(threadId)}${rest}`
}

async function postVoid(path: string, body: unknown): Promise<void> {
  await requestVoid(path, await jsonInit("POST", body))
}

async function putVoid(path: string, body: unknown): Promise<void> {
  await requestVoid(path, await jsonInit("PUT", body))
}

/** URL of an image a transcript item refers to, usable as an `<img>` src; the backend serves it as the ref's type. */
export function threadImageUrl(threadId: ThreadId, image: ImageRef): string {
  const path = threadPath(threadId, `/images/${encodeURIComponent(image.id)}${toQuery({ mime: image.mimeType })}`)
  return `${getApiBase()}${path}`
}

export function fetchHarnesses(signal?: AbortSignal): Promise<Harness[]> {
  return request<Harness[]>("/threads/harnesses", { signal })
}

export function fetchThreads(filter: ThreadListFilter = {}, signal?: AbortSignal): Promise<ThreadSummary[]> {
  return request<ThreadSummary[]>(`/threads${toQuery({ archived: filter.archived, cwd: filter.cwd })}`, { signal })
}

/** Start a thread, registered to the current user. */
export function postThread(thread: NewThread): Promise<ThreadSummary> {
  return post<ThreadSummary>("/threads", thread)
}

export function searchThreads(query: string, signal?: AbortSignal): Promise<ThreadSearchResult[]> {
  return request<ThreadSearchResult[]>(`/threads/search${toQuery({ q: query })}`, { signal })
}

export function fetchThread(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadSummary> {
  return request<ThreadSummary>(threadPath(threadId), { signal })
}

/** The whole persisted transcript, oldest first. */
export async function fetchThreadItems(threadId: ThreadId, signal?: AbortSignal): Promise<TranscriptItem[]> {
  const { items } = await request<{ items: TranscriptItem[] }>(threadPath(threadId, "/items"), { signal })
  return items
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

/** The active-branch transcript of a Pi or OMP session file that is not a thread (contract legacy-session-transcript). */
export async function fetchLegacySessionItems(sessionId: string, signal?: AbortSignal): Promise<LegacySessionItems> {
  const path = `/threads/legacy/${encodeURIComponent(sessionId)}/items`
  const { items, complete } = await request<LegacySessionItems>(path, { signal })
  return { items: withImagesOnApiBase(items), complete }
}

/** An imported thread's history before the import, read from its original file (contract imported-threads). */
export async function fetchThreadHistory(threadId: ThreadId, signal?: AbortSignal): Promise<LegacySessionItems> {
  const { items, complete } = await request<LegacySessionItems>(threadPath(threadId, "/history"), { signal })
  return { items: withImagesOnApiBase(items), complete }
}

/** Interactive Pi and OMP session files not imported yet, newest first. */
export function fetchImportableSessions(filter: ThreadListFilter = {}, signal?: AbortSignal): Promise<ImportableSession[]> {
  const query = toQuery({ archived: filter.archived, cwd: filter.cwd })
  return request<ImportableSession[]>(`/threads/importable${query}`, { signal })
}

/** The session file's thread, imported now when it was not yet; registered to the current user. */
export function importSession(sessionId: string): Promise<ThreadSummary> {
  return post<ThreadSummary>("/threads/import", { sessionId })
}

export function sendToThread(threadId: ThreadId, text: string, images: OutgoingImage[], mode: SendMode): Promise<void> {
  return postVoid(threadPath(threadId, "/send"), { text, images, mode })
}

/** A finished `!`/`!!` command; `exitCode` is null when it was killed for its timeout. */
export interface ThreadShellRun {
  output: string
  exitCode: number | null
  truncated: boolean
}

/** Run a shell command in the thread's folder, recorded as a UI part; with `context` (`!`) its output goes with the next send. */
export function runThreadShell(threadId: ThreadId, command: string, context: boolean): Promise<ThreadShellRun> {
  return post<ThreadShellRun>(threadPath(threadId, "/shell"), { command, context })
}

export function interruptThread(threadId: ThreadId): Promise<void> {
  return postVoid(threadPath(threadId, "/interrupt"), {})
}

export function putThreadModel(threadId: ThreadId, model: ModelRef): Promise<void> {
  return putVoid(threadPath(threadId, "/model"), { model })
}

export function pinThread(threadId: ThreadId, pinned: boolean): Promise<void> {
  return putVoid(threadPath(threadId, "/pin"), { pinned })
}

export function archiveThread(threadId: ThreadId, archived: boolean): Promise<void> {
  return postVoid(threadPath(threadId, "/archive"), { archived })
}

export function deleteThread(threadId: ThreadId): Promise<void> {
  return requestVoid(threadPath(threadId), { method: "DELETE" })
}

export function fetchThreadCommands(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadCommand[]> {
  return request<ThreadCommand[]>(threadPath(threadId, "/commands"), { signal })
}

export function runThreadCommand(threadId: ThreadId, name: string, args: string): Promise<void> {
  return postVoid(threadPath(threadId, "/command"), { name, args })
}

export function answerThreadDialog(threadId: ThreadId, dialogId: string, answer: Json): Promise<void> {
  return postVoid(threadPath(threadId, `/dialogs/${encodeURIComponent(dialogId)}`), { answer })
}

/** Context the next turn sees, not a user message. */
export function injectThreadContext(threadId: ThreadId, text: string): Promise<void> {
  return postVoid(threadPath(threadId, "/context"), { text })
}

/** The turns the thread can return to, one checkpoint per completed turn, oldest first. */
export function fetchThreadCheckpoints(threadId: ThreadId, signal?: AbortSignal): Promise<Checkpoint[]> {
  return request<Checkpoint[]>(threadPath(threadId, "/checkpoints"), { signal })
}

/**
 * Drop every turn after the checkpoint's turn, with `restoreFiles` the workspace changes too. Answers once done;
 * the engine emits no item removal, so the caller re-reads the items.
 */
export function rewindThread(threadId: ThreadId, checkpointId: CheckpointId, restoreFiles: boolean): Promise<void> {
  return postVoid(threadPath(threadId, "/rewind"), { checkpointId, restoreFiles })
}

/** A new thread holding the transcript up to the checkpoint, registered to the current user. */
export function forkThread(threadId: ThreadId, checkpointId: CheckpointId): Promise<ThreadSummary> {
  return post<ThreadSummary>(threadPath(threadId, "/fork"), { checkpointId })
}

/** A hidden fork of the thread at its latest checkpoint, for a `/btw` side question; thread lists never show it. */
export function postSideQuestion(threadId: ThreadId): Promise<ThreadSummary> {
  return post<ThreadSummary>(threadPath(threadId, "/side-questions"), {})
}

/** The thread's side-question forks, oldest first. */
export function fetchSideQuestions(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadSummary[]> {
  return request<ThreadSummary[]>(threadPath(threadId, "/side-questions"), { signal })
}

export function fetchThreadContextUsage(threadId: ThreadId, signal?: AbortSignal): Promise<ContextUsage> {
  return request<ContextUsage>(threadPath(threadId, "/context-usage"), { signal })
}

/** The thread's open secret requests, oldest first. */
export async function fetchThreadSecrets(threadId: ThreadId, signal?: AbortSignal): Promise<OpenSecretRequest[]> {
  const { requests } = await request<{ requests: OpenSecretRequest[] }>(threadPath(threadId, "/secrets"), { signal })
  return requests
}

const SECRET_REFERENCE_PREFIXES = ["bw://", "op://"]

/** Answer with a `bw://` or `op://` reference (resolved by the backend), else with the literal value; a refused answer throws its 422 message. */
export function answerThreadSecret(threadId: ThreadId, requestId: string, answer: string): Promise<void> {
  const isReference = SECRET_REFERENCE_PREFIXES.some((prefix) => answer.startsWith(prefix))
  const body = isReference ? { reference: answer } : { value: answer }
  return postVoid(threadPath(threadId, `/secrets/${encodeURIComponent(requestId)}`), body)
}

export function declineThreadSecret(threadId: ThreadId, requestId: string): Promise<void> {
  return postVoid(threadPath(threadId, `/secrets/${encodeURIComponent(requestId)}`), { decline: true })
}

/** The thread's UI-only tool output, oldest first. */
export async function fetchThreadUiParts(threadId: ThreadId, signal?: AbortSignal): Promise<UiPart[]> {
  const path = threadPath(threadId, "/ui-parts")
  const { parts } = await request<{ parts?: UiPart[] }>(path, { signal })
  if (!Array.isArray(parts)) throw new Error(`${path} answered without a parts list`)
  return parts
}

export function fetchThreadUsage(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadUsage> {
  return request<ThreadUsage>(threadPath(threadId, "/usage"), { signal })
}

/** Quota meters per harness that reports them. */
export function fetchHarnessUsage(signal?: AbortSignal): Promise<HarnessUsage[]> {
  return request<HarnessUsage[]>("/threads/usage", { signal })
}
