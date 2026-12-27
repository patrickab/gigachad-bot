// The rows of the Pi session lists (sidebar, session picker, workspace picker, tab dots, notifications): the user's threads.
// React binds them in `features/threads/threadSessions.ts`.
// - Lists stay live while watched: `threads_changed` (the backend announces every owned thread, subscribed or not),
//   every open of the thread socket, the first too, and the app returning to the foreground re-read them
// - The socket is followed only once the loaded config grants host access: the backend refuses it to every other login
// - Unread marks are gigachad-side and follow `updatedAt`: a thread is unread once its `updatedAt` passed the one last read; a
//   thread seen for the first time counts as read (baseline), so old threads do not all show unread. Persisted in the
//   platform's storage, read on first use (the platform is configured after this module loads)
// - An archived, restored, pinned, unpinned or deleted session shows its new state in the list of every session at once, before the re-read
// - Btw forks never arrive here: the backend's list routes leave them out
import {
  archiveThread, deleteThread, fetchThreadHistory, fetchThreadItems, fetchThreads, pinThread, renameThread, searchThreads, type ThreadListFilter,
} from "../api"
import { clientPlatform, onForeground, onStorageChange } from "../setup"
import { isThreadSocketOpen, observeThreadSocket } from "../streams/threadSocket"
import { liveThread } from "./liveThread"
import { backendConfigResource } from "./resources"
import { createResource, onResourcesReset, type Resource } from "./resource"
import { loadThreadState } from "./transcript"
import type { ThreadSearchResult, ThreadSummary, Transcript } from "./threadTypes"

/** Shown for a row whose thread names no title. */
export const UNTITLED_SESSION = "Untitled session"
/** How long a provider likely keeps a prompt cached after a thread's last change: the shortest common lifetime (Anthropic's 5 min). */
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
  /** Known only to lists that watch their sessions' workspaces (`useHeldWorkspaces`). */
  workspaceJob?: WorkspaceJob
  /** Why the merge of its work stands still until the user acts; known like `workspaceJob`. */
  mergeFailure?: string
  /** Absent while no wave of the session is at work; known only to lists that read the waves (`useSupervisedWork`). */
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

// Read marks: thread id -> the `updatedAt` the user last read

/** Null until first read. */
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

/** Remember each thread's newest `updatedAt`; a thread not seen before gets it as its baseline read mark. */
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

// Lists

const sameRows = (current: SessionRow[], next: SessionRow[]) => JSON.stringify(current) === JSON.stringify(next)

/** More announced threads than this are read as the whole list: their ids would fill the URL. */
const MAX_THREADS_READ_BY_ID = 20

/** One list of the backend's, of which a change re-reads the changed threads only. */
interface RowList {
  rows: Resource<SessionRow[]>
  /** What the backend last answered per thread id: the rows also hold changes shown ahead of their re-read. */
  threads: Map<string, ThreadSummary>
  /** Threads announced as changed and not read since. An announcement during a read replaces the entry, so that read does not clear it. */
  changed: Map<string, symbol>
  /** Set while anything may have changed unannounced, so only the whole list tells. */
  outdated: symbol | null
}

/** The ids that bring `list` up to date, null for all: a thread it does not hold, or an import, may hide or show others (an import its original). */
function idsToRead(list: RowList): string[] | null {
  const ids = [...list.changed.keys()]
  const isPartEnough = list.outdated === null && ids.length > 0 && ids.length <= MAX_THREADS_READ_BY_ID
  const isAloneAffected = (id: string) => {
    const thread = list.threads.get(id)
    return thread !== undefined && !thread.imported
  }
  return isPartEnough && ids.every(isAloneAffected) ? ids : null
}

async function readRows(list: RowList, filter: ThreadListFilter, signal: AbortSignal): Promise<SessionRow[]> {
  const { outdated } = list
  const changed = new Map(list.changed)
  // Changes made from here on must be announced for the answer to stay true
  const hearsChanges = watchers > 0 && isThreadSocketOpen()
  const threadIds = idsToRead(list)
  const threads = await fetchThreads(threadIds ? { ...filter, threadIds } : filter, signal)
  noteThreads(threads)
  if (threadIds) for (const id of threadIds) list.threads.delete(id)
  else list.threads.clear()
  for (const thread of threads) list.threads.set(thread.threadId, thread)
  for (const [id, announced] of changed) if (list.changed.get(id) === announced) list.changed.delete(id)
  if (hearsChanges && list.outdated === outdated) list.outdated = null
  return sessionRows([...list.threads.values()])
}

/** One list per filter, keyed by the filter's JSON; an unchanged answer keeps the list, so a quiet re-read re-renders nothing. */
const rowListsByKey = new Map<string, RowList>()

function listKey({ cwd, archived }: ThreadListFilter): string {
  return JSON.stringify({ cwd, archived })
}

/** The rows of `filter`, newest first. */
export function sessionRowList(filter: ThreadListFilter = {}): Resource<SessionRow[]> {
  const key = listKey(filter)
  let list = rowListsByKey.get(key)
  if (!list) {
    const created: RowList = {
      rows: createResource((signal) => readRows(created, JSON.parse(key) as ThreadListFilter, signal), { same: sameRows }),
      threads: new Map(),
      changed: new Map(),
      outdated: Symbol("never read"),
    }
    list = created
    rowListsByKey.set(key, list)
  }
  return list.rows
}

/** Have the next read of every list read it whole. */
function outdateLists() {
  for (const list of rowListsByKey.values()) list.outdated = Symbol("outdated")
}

onResourcesReset(outdateLists)

/** Re-read every list whole. */
function invalidateLists() {
  outdateLists()
  for (const list of rowListsByKey.values()) list.rows.invalidate()
}

/** Re-read `threadIds` in every list. */
function invalidateThreads(threadIds: readonly string[]) {
  for (const list of rowListsByKey.values()) {
    for (const id of threadIds) list.changed.set(id, Symbol(id))
    list.rows.invalidate()
  }
}

let watchers = 0
let stopWatching: (() => void) | null = null

/**
 * Follow the thread socket while the loaded config grants host access: the backend refuses it to every other login, whose
 * socket would reconnect forever and show the whole app as "Reconnecting". The config is only followed here, never loaded:
 * a caller without a bound would keep a hung startup read alive that its retry then joins.
 * The lists are usually read before the socket opens, so they are read again once it does: a change in between is announced to nobody.
 */
function startWatching(): () => void {
  let stopObserving: (() => void) | null = null
  const followHostAccess = () => {
    const config = backendConfigResource.get()
    if (!config) return
    if (!config.host_access) {
      stopObserving?.()
      stopObserving = null
      return
    }
    stopObserving ??= observeThreadSocket({ onThreadsChanged: invalidateThreads, onOpen: invalidateLists }, { hold: true })
  }
  const stopFollowing = backendConfigResource.subscribe(() => {
    const wasObserving = stopObserving !== null
    followHostAccess()
    // A thread's own subscription may have opened the socket already: no open follows
    if (!wasObserving && stopObserving && isThreadSocketOpen()) invalidateLists()
  })
  followHostAccess()
  const stopForeground = onForeground(invalidateLists)
  return () => {
    stopFollowing()
    stopObserving?.()
    stopForeground()
  }
}

/** Keep every session row list live while anything watches; returns the stop. */
export function watchSessionRows(): () => void {
  watchers += 1
  stopWatching ??= startWatching()
  return () => {
    watchers -= 1
    if (watchers > 0) return
    stopWatching?.()
    stopWatching = null
    outdateLists() // nothing announces the changes from now on
  }
}

/** Call `listener` with every thread of the list of every session each time it is read; keeps the list live. Returns the stop. */
export function observeSessionThreads(listener: (threads: ThreadSummary[]) => void): () => void {
  const list = sessionRowList()
  const deliver = () => {
    const rows = list.get()
    if (rows) listener(rows.map((row) => row.thread))
  }
  const unsubscribe = list.subscribe(deliver)
  const stop = watchSessionRows()
  list.load().catch(() => undefined)
  return () => {
    unsubscribe()
    stop()
  }
}

// Actions

/**
 * The listed thread of Pi session `sessionId`: the thread with that id or imported from that file. Null when none is listed
 * (a factory agent's session, contract legacy-session-transcript).
 */
export async function threadOfSession(sessionId: string): Promise<ThreadSummary | null> {
  const rows = await sessionRowList().load()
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
    const list = sessionRowList()
    const rows = list.get()
    if (rows) list.set(rows.map((listed) => (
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
  const list = sessionRowList()
  const rows = list.get()
  if (rows) list.set(change(rows))
  invalidateLists()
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

/**
 * The newest page of `row`'s thread, an imported one's history before it when the page reaches the thread's start.
 *
 * A thread held live and loaded (open in a tab) answers from its live state, without a request.
 */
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
