// The rows of the agent session lists: reading them, keeping them live, their unread marks and the actions on a row.
import {
  archiveThread, deleteThread, fetchThreadHistory, fetchThreadItems, fetchThreads, pinThread, renameThread, searchThreads,
} from "../api"
import { clientPlatform, onForeground, onStorageChange } from "../setup"
import { isThreadSocketOpen, observeThreadSocket } from "../streams/threadSocket"
import { liveThread } from "./liveThread"
import { backendConfigResource, KEEP_EQUAL } from "./resources"
import { createResource, onResourcesReset } from "./resource"
import { loadThreadState } from "./transcript"
import type { ThreadSearchResult, ThreadSummary, Transcript } from "./threadTypes"

/** Shown for a row whose thread names no title. */
export const UNTITLED_SESSION = "Untitled session"
/** How long a provider likely keeps a prompt cached after a thread's last change: the shortest common lifetime. */
export const PROMPT_CACHE_LIFETIME_MS = 5 * 60_000
const READ_MARKS_KEY = "thread-read-marks"
const SESSION_FILE_SUFFIX = ".jsonl"
/** The shortest query the engine's thread search accepts. */
const MIN_CONTENT_QUERY_LENGTH = 2

/** One row of a session list: a thread. */
export interface SessionRow {
  /** The thread id. */
  key: string
  title: string
  cwd: string
  updatedAt: string
  pinned: boolean
  thread: ThreadSummary
}

export interface SessionNode {
  row: SessionRow
  forks: SessionNode[]
}

/** The review or merge of a session's work that runs, or is due, without its agent. */
export type WorkspaceJob = "Reviewing" | "Merging" | "Merge scheduled"

/** What the factory does for a session that started waves: whether it builds one, and whether it reviews or merges one. */
export interface FactoryWork {
  building: boolean
  merging: boolean
}

/** What a row's dot shows. */
export interface SessionStatus {
  running: boolean
  waiting: boolean
  failed: boolean
  unread: boolean
  /** Until when the prompt cache is likely warm (epoch ms), absent while running. */
  cachedUntil?: number
  /** Known only to lists that watch their sessions' workspaces. */
  workspaceJob?: WorkspaceJob
  /** Why the merge of its work stands still until the user acts; known like `workspaceJob`. */
  mergeFailure?: string
  /** How many decisions of the session wait for the user, from all its reports; known only to lists that read the reports. */
  openDecisions?: number
  /** Absent while no wave of the session is at work; known only to lists that read the waves. */
  factoryWork?: FactoryWork
  /** Whether subagents it started still work, which may outlast its own turn; absent where nothing reads them. */
  hasSubagents?: boolean
}

export const IDLE_SESSION_STATUS: SessionStatus = { running: false, waiting: false, failed: false, unread: false }

/** The Pi session id of an imported thread's original file (`<time>_<id>.jsonl`, Pi and OMP alike), null when not imported. */
export function importedSessionId(thread: Pick<ThreadSummary, "imported">): string | null {
  const fileName = thread.imported?.path.split("/").pop()
  if (!fileName?.endsWith(SESSION_FILE_SUFFIX)) return null
  const stem = fileName.slice(0, -SESSION_FILE_SUFFIX.length)
  return stem.slice(stem.lastIndexOf("_") + 1) || null
}

function firstLine(text: string | null): string {
  return text?.trim().split("\n")[0] || UNTITLED_SESSION
}

function threadRow(thread: ThreadSummary): SessionRow {
  const { threadId: key, cwd, updatedAt, pinned } = thread
  return { key, title: firstLine(thread.title), cwd, updatedAt, pinned, thread }
}

const byNewest = (left: SessionRow, right: SessionRow) => Date.parse(right.updatedAt) - Date.parse(left.updatedAt)

/** The rows of `threads`, newest first. */
export function sessionRows(threads: readonly ThreadSummary[]): SessionRow[] {
  return threads.map(threadRow).sort(byNewest)
}

/** Forks nested under the thread they branched from, newest first; a fork whose parent is not in `rows` is a root. */
export function sessionForest(rows: readonly SessionRow[]): SessionNode[] {
  const nodes = new Map(rows.map((row) => [row.key, { row, forks: [] as SessionNode[] }]))
  const roots: SessionNode[] = []
  for (const row of [...rows].sort(byNewest)) {
    const node = nodes.get(row.key)!
    const parentKey = row.thread.parentThreadId
    const parent = parentKey === null ? undefined : nodes.get(parentKey)
    if (parent && parent !== node) parent.forks.push(node)
    else roots.push(node)
  }
  return roots
}

/** Whether `thread` changed since the `updatedAt` the user last read (`readMark`); never while it runs or before a baseline. */
export function isUnread(thread: Pick<ThreadSummary, "status" | "updatedAt">, readMark: string | undefined): boolean {
  if (thread.status === "running" || readMark === undefined) return false
  return Date.parse(thread.updatedAt) > Date.parse(readMark)
}

/** The dot of `row`, given its read mark. An idle row's cache is warm for `PROMPT_CACHE_LIFETIME_MS` after its last change. */
export function sessionStatus(row: SessionRow, readMark: string | undefined): SessionStatus {
  const cachedUntil = Date.parse(row.updatedAt) + PROMPT_CACHE_LIFETIME_MS
  const { status } = row.thread
  const running = status === "running"
  return {
    running,
    waiting: status === "waiting",
    failed: status === "failed",
    unread: isUnread(row.thread, readMark),
    ...(!running && { cachedUntil }),
  }
}

/** Thread id -> the `updatedAt` the user last read, null until read from storage: the platform is configured after this module loads. */
let readMarks: Record<string, string> | null = null
/** The newest `updatedAt` a list showed per thread, what `markThreadRead` records. */
const latestUpdatedAt = new Map<string, string>()
const markListeners = new Set<() => void>()
let stopStorageSync: (() => void) | null = null

function readStoredMarks(): Record<string, string> {
  try {
    const stored: unknown = JSON.parse(clientPlatform().storage.get(READ_MARKS_KEY) ?? "{}")
    if (typeof stored !== "object" || stored === null || Array.isArray(stored)) return {}
    return Object.fromEntries(Object.entries(stored).filter((entry): entry is [string, string] => typeof entry[1] === "string"))
  } catch {
    return {}
  }
}

/** Per thread id the `updatedAt` the user last read; the same object until the marks change. */
export function currentReadMarks(): Record<string, string> {
  readMarks ??= readStoredMarks()
  return readMarks
}

function storeMarks(next: Record<string, string>) {
  readMarks = next
  clientPlatform().storage.set(READ_MARKS_KEY, JSON.stringify(next))
  for (const listener of markListeners) listener()
}

/** Remember each thread's newest `updatedAt`. A thread not seen before counts as read, so old threads do not all show unread. */
function noteThreads(threads: readonly ThreadSummary[]) {
  const marks = currentReadMarks()
  const baselines: Record<string, string> = {}
  for (const thread of threads) {
    latestUpdatedAt.set(thread.threadId, thread.updatedAt)
    if (marks[thread.threadId] === undefined) baselines[thread.threadId] = thread.updatedAt
  }
  if (Object.keys(baselines).length > 0) storeMarks({ ...marks, ...baselines })
}

/** Clear the unread mark of `threadId`, e.g. while it is in view. */
export function markThreadRead(threadId: string): void {
  const latest = latestUpdatedAt.get(threadId)
  const marks = currentReadMarks()
  if (latest === undefined || marks[threadId] === latest) return
  storeMarks({ ...marks, [threadId]: latest })
}

/** Marks another app instance (browser tab) wrote. */
function syncMarks(key: string | null) {
  if (key !== READ_MARKS_KEY) return
  readMarks = readStoredMarks()
  for (const listener of markListeners) listener()
}

/** Call `listener` whenever the read marks change, here or in another app instance. Returns the unsubscribe. */
export function subscribeReadMarks(listener: () => void): () => void {
  markListeners.add(listener)
  stopStorageSync ??= onStorageChange(syncMarks)
  return () => {
    markListeners.delete(listener)
    if (markListeners.size > 0) return
    stopStorageSync?.()
    stopStorageSync = null
  }
}

/** More announced threads than this are read as the whole list: their ids would fill the URL. */
const MAX_THREADS_READ_BY_ID = 20

/** What the backend last answered per thread id: the rows also hold changes shown ahead of their re-read. */
const answeredThreads = new Map<string, ThreadSummary>()
/** Threads announced as changed and not read since. An announcement during a read replaces the entry, so that read does not clear it. */
const changedThreads = new Map<string, symbol>()
/** Set while anything may have changed unannounced, so only the whole list tells. */
let outdated: symbol | null = Symbol("never read")

/** The ids that bring the list up to date, undefined for all: a thread it does not hold, or an import, may hide or show others (an import its original). */
function idsToRead(): string[] | undefined {
  const ids = [...changedThreads.keys()]
  const isPartEnough = outdated === null && ids.length > 0 && ids.length <= MAX_THREADS_READ_BY_ID
  const isAloneAffected = (id: string) => {
    const thread = answeredThreads.get(id)
    return thread !== undefined && !thread.imported
  }
  return isPartEnough && ids.every(isAloneAffected) ? ids : undefined
}

async function readRows(signal: AbortSignal): Promise<SessionRow[]> {
  const outdatedBefore = outdated
  const changedBefore = new Map(changedThreads)
  // Changes made from here on must be announced for the answer to stay true
  const hearsChanges = watchers > 0 && isThreadSocketOpen()
  const threadIds = idsToRead()
  const threads = await fetchThreads(threadIds, signal)
  noteThreads(threads)
  if (threadIds) for (const id of threadIds) answeredThreads.delete(id)
  else answeredThreads.clear()
  for (const thread of threads) answeredThreads.set(thread.threadId, thread)
  for (const [id, announced] of changedBefore) if (changedThreads.get(id) === announced) changedThreads.delete(id)
  if (hearsChanges && outdated === outdatedBefore) outdated = null
  return sessionRows([...answeredThreads.values()])
}

/** The rows of every session, newest first. A change re-reads the changed threads only. */
export const sessionRowsResource = createResource(readRows, KEEP_EQUAL)

/** Have the next read read the whole list. */
function outdateList() {
  outdated = Symbol("outdated")
}

onResourcesReset(outdateList)

/** Re-read the whole list. */
function invalidateList() {
  outdateList()
  sessionRowsResource.invalidate()
}

/** Re-read `threadIds` alone where that is enough. */
function invalidateThreads(threadIds: readonly string[]) {
  for (const id of threadIds) changedThreads.set(id, Symbol(id))
  sessionRowsResource.invalidate()
}

let watchers = 0
let stopWatching: (() => void) | null = null

/** Keep the list live through the thread socket and on every return to the foreground. Returns the stop. */
function startWatching(): () => void {
  let stopObserving: (() => void) | null = null
  const followHostAccess = () => {
    // Followed, never loaded here: a load without a time bound would keep a hung startup read alive
    const config = backendConfigResource.get()
    if (!config) return
    // The backend refuses the socket to every other login: it would reconnect forever and show the app as reconnecting
    if (!config.host_access) {
      stopObserving?.()
      stopObserving = null
      return
    }
    // A change before the socket opened was announced to nobody, so an open reads the list again
    stopObserving ??= observeThreadSocket({ onThreadsChanged: invalidateThreads, onOpen: invalidateList }, { hold: true })
  }
  const stopFollowing = backendConfigResource.subscribe(() => {
    const wasObserving = stopObserving !== null
    followHostAccess()
    // A thread's own subscription may have opened the socket already: no open follows
    if (!wasObserving && stopObserving && isThreadSocketOpen()) invalidateList()
  })
  followHostAccess()
  const stopForeground = onForeground(invalidateList)
  return () => {
    stopFollowing()
    stopObserving?.()
    stopForeground()
  }
}

/** Keep the session rows live while anything watches; returns the stop. */
export function watchSessionRows(): () => void {
  watchers += 1
  stopWatching ??= startWatching()
  return () => {
    watchers -= 1
    if (watchers > 0) return
    stopWatching?.()
    stopWatching = null
    outdateList() // nothing announces the changes from now on
  }
}

/** Call `listener` with every thread of the list of every session each time it is read; keeps the list live. Returns the stop. */
export function observeSessionThreads(listener: (threads: ThreadSummary[]) => void): () => void {
  const deliver = () => {
    const rows = sessionRowsResource.get()
    if (rows) listener(rows.map((row) => row.thread))
  }
  const unsubscribe = sessionRowsResource.subscribe(deliver)
  const stop = watchSessionRows()
  sessionRowsResource.load().catch(() => undefined)
  return () => {
    unsubscribe()
    stop()
  }
}

/** The listed thread of Pi session `sessionId`: the thread with that id or imported from that file. Null when none is listed, e.g. for a factory agent's session. */
export async function threadOfSession(sessionId: string): Promise<ThreadSummary | null> {
  const rows = await sessionRowsResource.load()
  const isSession = (thread: ThreadSummary) => thread.threadId === sessionId || importedSessionId(thread) === sessionId
  return rows.find((row) => isSession(row.thread))?.thread ?? null
}

/** Threads whose pin request runs: what a row shows is still the old state, so another toggle of it is ignored. */
const pinning = new Set<string>()

export async function pinSessionRow(row: SessionRow, pinned: boolean): Promise<void> {
  const { threadId } = row.thread
  if (pinning.has(threadId)) return
  pinning.add(threadId)
  try {
    await pinThread(threadId, pinned)
    // Shown at once; only this thread changed, so it alone is read again
    const rows = sessionRowsResource.get()
    if (rows) sessionRowsResource.set(rows.map((listed) => (
      listed.key === row.key ? { ...listed, pinned, thread: { ...listed.thread, pinned } } : listed
    )))
    invalidateThreads([threadId])
  } finally {
    pinning.delete(threadId)
  }
}

/** Names the session, also in Pi's terminal. */
export async function renameSessionRow(row: SessionRow, title: string): Promise<void> {
  await renameThread(row.thread.threadId, title)
  invalidateThreads([row.thread.threadId])
}

/** Show a finished change in the list of every session without waiting for its re-read, which then confirms it. */
function applyToSessionList(change: (rows: SessionRow[]) => SessionRow[]) {
  const rows = sessionRowsResource.get()
  if (rows) sessionRowsResource.set(change(rows))
  invalidateList()
}

export async function archiveSessionRow(row: SessionRow, archived: boolean): Promise<ThreadSummary> {
  await archiveThread(row.thread.threadId, archived)
  applyToSessionList((rows) => rows.map((listed) => (
    listed.key === row.key ? { ...listed, thread: { ...listed.thread, archived } } : listed
  )))
  return row.thread
}

export async function deleteSessionRow(row: SessionRow): Promise<ThreadSummary> {
  await deleteThread(row.thread.threadId)
  applyToSessionList((rows) => rows.filter(({ key }) => key !== row.key))
  return row.thread
}

/** The newest page of `row`'s thread, or all that is loaded while it is held live. An imported thread's history leads it once the page reaches the thread's start. */
export async function readSessionTranscript(row: SessionRow, signal?: AbortSignal): Promise<Transcript> {
  const { threadId, imported, status } = row.thread
  const live = liveThread(threadId).store.get()
  if (live.isLoaded) return live.thread.transcript

  const [{ items, earlier }, history] = await Promise.all([
    fetchThreadItems(threadId, { signal }),
    imported ? fetchThreadHistory(threadId, signal).then((read) => read.items) : [],
  ])
  return loadThreadState(threadId, items, status, [], earlier ? [] : history).transcript
}

/** Threads whose transcripts match `query`, none for a query too short for the engine, which would refuse it. */
export async function searchSessionThreads(query: string, signal?: AbortSignal): Promise<ThreadSearchResult[]> {
  const trimmed = query.trim()
  return trimmed.length >= MIN_CONTENT_QUERY_LENGTH ? searchThreads(trimmed, signal) : []
}
