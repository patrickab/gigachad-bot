// The rows of the Pi session lists (sidebar, session picker, workspace picker, tab dots, notifications): the user's threads
// merged with the interactive Pi and OMP session files not imported yet (contract pi-tab-threads, "Old interactive sessions").
// - Lists stay live: `threads_changed`, a socket reopen, window focus and a poll re-read them; the backend announces a status
//   change only for subscribed threads, so the poll catches the rest
// - A file imported meanwhile never shows twice: an importable row whose session id an imported thread carries is dropped
// - Unread marks are gigachad-side and follow `updatedAt`: a thread is unread once its `updatedAt` passed the one last read; a
//   thread seen for the first time counts as read (baseline), so old threads do not all show unread. Persisted in localStorage
// - Btw forks never arrive here: the backend's list routes leave them out
// - Works with threadSocket (live frames) and `lib/backend/api/threads.ts`
import { useEffect, useSyncExternalStore } from "react"
import {
  ApiError, archiveThread, deleteThread, fetchImportableSessions, fetchLegacySessionItems, fetchThreadHistory, fetchThreadItems, fetchThreads,
  importSession, pinThread, searchThreads, type ThreadListFilter,
} from "@/lib/backend/api"
import type { ImportableSession } from "@/lib/domain/threads"
import { createResource, type Resource } from "@/lib/resource"
import { readStorage, writeStorage } from "@/lib/storage"
import { observeThreadSocket } from "./threadSocket"
import { loadThreadState } from "./transcript"
import { useResource } from "./useResource"
import type { ThreadSearchResult, ThreadSummary, Transcript } from "./types"

export type { ImportableSession }

/** Shown for a row whose thread or file names no title. */
export const UNTITLED_SESSION = "Untitled session"
/** How long a provider likely keeps a prompt cached after a thread's last change: the shortest common lifetime (Anthropic's 5 min). */
export const PROMPT_CACHE_LIFETIME_MS = 5 * 60_000
const POLL_MS = 30_000
const READ_MARKS_KEY = "thread-read-marks"
const SESSION_FILE_SUFFIX = ".jsonl"
const NOT_FOUND = 404

interface SessionRowFields {
  /** The thread id, or `import:<session id>` for a file not imported yet. */
  key: string
  title: string
  cwd: string
  updatedAt: string
  pinned: boolean
}

/** One row of a session list: a thread, or an interactive session file that opens by importing it. */
export type SessionRow =
  | (SessionRowFields & { kind: "thread"; thread: ThreadSummary })
  | (SessionRowFields & { kind: "importable"; session: ImportableSession })

export interface SessionNode {
  row: SessionRow
  forks: SessionNode[]
}

/** What a row's dot shows. */
export interface SessionStatus {
  running: boolean
  waiting: boolean
  failed: boolean
  unread: boolean
  /** Until when the prompt cache is likely warm (epoch ms), absent while running. */
  cachedUntil?: number
}

const IDLE_STATUS: SessionStatus = { running: false, waiting: false, failed: false, unread: false }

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
  return { kind: "thread", key, title: firstLine(thread.title), cwd, updatedAt, pinned, thread }
}

function importableRow(session: ImportableSession): SessionRow {
  const { cwd, updatedAt } = session
  return { kind: "importable", key: `import:${session.sessionId}`, title: firstLine(session.title), cwd, updatedAt, pinned: false, session }
}

const byNewest = (left: SessionRow, right: SessionRow) => Date.parse(right.updatedAt) - Date.parse(left.updatedAt)

/** Threads and importable files as one list, newest first; a file an imported thread already holds is left out. */
export function sessionRows(threads: readonly ThreadSummary[], importables: readonly ImportableSession[]): SessionRow[] {
  const importedIds = new Set(threads.map(importedSessionId))
  const notImported = importables.filter((session) => !importedIds.has(session.sessionId))
  return [...threads.map(threadRow), ...notImported.map(importableRow)].sort(byNewest)
}

/** Forks nested under the thread they branched from, newest first; a fork whose parent is not in `rows` is a root. */
export function sessionForest(rows: readonly SessionRow[]): SessionNode[] {
  const nodes = new Map(rows.map((row) => [row.key, { row, forks: [] as SessionNode[] }]))
  const roots: SessionNode[] = []
  for (const row of [...rows].sort(byNewest)) {
    const node = nodes.get(row.key)!
    const parentKey = row.kind === "thread" ? row.thread.parentThreadId : null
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
  if (row.kind === "importable") return { ...IDLE_STATUS, cachedUntil }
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

let readMarks = readStoredMarks()
/** The newest `updatedAt` a list showed per thread, what `markThreadRead` records. */
const latestUpdatedAt = new Map<string, string>()
const markListeners = new Set<() => void>()

function readStoredMarks(): Record<string, string> {
  try {
    const stored: unknown = JSON.parse(readStorage(READ_MARKS_KEY) ?? "{}")
    if (typeof stored !== "object" || stored === null || Array.isArray(stored)) return {}
    return Object.fromEntries(Object.entries(stored).filter((entry): entry is [string, string] => typeof entry[1] === "string"))
  } catch {
    return {}
  }
}

function storeMarks(next: Record<string, string>) {
  readMarks = next
  writeStorage(READ_MARKS_KEY, JSON.stringify(next))
  for (const listener of markListeners) listener()
}

/** Remember each thread's newest `updatedAt`; a thread not seen before gets it as its baseline read mark. */
function noteThreads(threads: readonly ThreadSummary[]) {
  const baselines: Record<string, string> = {}
  for (const thread of threads) {
    latestUpdatedAt.set(thread.threadId, thread.updatedAt)
    if (readMarks[thread.threadId] === undefined) baselines[thread.threadId] = thread.updatedAt
  }
  if (Object.keys(baselines).length > 0) storeMarks({ ...readMarks, ...baselines })
}

/** Clear the unread mark of `threadId`, e.g. while it is in view. */
export function markThreadRead(threadId: string): void {
  const latest = latestUpdatedAt.get(threadId)
  if (latest === undefined || readMarks[threadId] === latest) return
  storeMarks({ ...readMarks, [threadId]: latest })
}

function subscribeMarks(listener: () => void): () => void {
  markListeners.add(listener)
  if (markListeners.size === 1) window.addEventListener("storage", syncMarks)
  return () => {
    markListeners.delete(listener)
    if (markListeners.size === 0) window.removeEventListener("storage", syncMarks)
  }
}

/** Marks another browser tab wrote. */
function syncMarks(event: StorageEvent) {
  if (event.key !== READ_MARKS_KEY) return
  readMarks = readStoredMarks()
  for (const listener of markListeners) listener()
}

function useReadMarks(): Record<string, string> {
  return useSyncExternalStore(subscribeMarks, () => readMarks, () => readMarks)
}

// Lists

const sameRows = (current: SessionRow[], next: SessionRow[]) => JSON.stringify(current) === JSON.stringify(next)

async function readRows(filter: ThreadListFilter, signal: AbortSignal): Promise<SessionRow[]> {
  const [threads, importables] = await Promise.all([fetchThreads(filter, signal), fetchImportableSessions(filter, signal)])
  noteThreads(threads)
  return sessionRows(threads, importables)
}

/** One merged list per filter, keyed by the filter's JSON; an unchanged answer keeps the list, so a quiet poll re-renders nothing. */
const rowListsByKey = new Map<string, Resource<SessionRow[]>>()

function rowLists(key: string): Resource<SessionRow[]> {
  let list = rowListsByKey.get(key)
  if (!list) {
    list = createResource((signal) => readRows(JSON.parse(key) as ThreadListFilter, signal), { same: sameRows })
    rowListsByKey.set(key, list)
  }
  return list
}

function listKey({ cwd, archived }: ThreadListFilter): string {
  return JSON.stringify({ cwd, archived })
}

const ALL_SESSIONS = listKey({})
const NO_ROWS: SessionRow[] = []

function invalidateLists() {
  for (const list of rowListsByKey.values()) list.invalidate()
}

let watchers = 0
let stopWatching: (() => void) | null = null

function startWatching(): () => void {
  const stopObserving = observeThreadSocket({ onThreadsChanged: invalidateLists, onOpen: invalidateLists }, { hold: true })
  const invalidateWhenVisible = () => {
    if (document.visibilityState === "visible") invalidateLists()
  }
  const poll = setInterval(invalidateLists, POLL_MS)
  window.addEventListener("focus", invalidateLists)
  document.addEventListener("visibilitychange", invalidateWhenVisible)
  return () => {
    stopObserving()
    clearInterval(poll)
    window.removeEventListener("focus", invalidateLists)
    document.removeEventListener("visibilitychange", invalidateWhenVisible)
  }
}

/** Keep every list live while anything watches; returns the stop. */
function watchLists(): () => void {
  watchers += 1
  stopWatching ??= startWatching()
  return () => {
    watchers -= 1
    if (watchers > 0) return
    stopWatching?.()
    stopWatching = null
  }
}

/** The merged rows of `filter`, newest first, kept live. */
export function useSessionRows(filter: ThreadListFilter = {}): { rows: SessionRow[]; loading: boolean; error: string | null } {
  const { value, error } = useResource(rowLists(listKey(filter)))
  useEffect(watchLists, [])
  return { rows: value ?? NO_ROWS, loading: value === undefined && error === null, error }
}

/** The dot of thread `threadId` from the list of every session, idle and read for null or a thread not listed. */
export function useThreadSessionStatus(threadId: string | null): SessionStatus {
  const { rows } = useSessionRows()
  const marks = useReadMarks()
  const row = threadId === null ? undefined : rows.find((candidate) => candidate.key === threadId)
  return row ? sessionStatus(row, marks[row.key]) : IDLE_STATUS
}

/** The dot of every row in `rows`, keyed by row key. */
export function useSessionStatuses(rows: readonly SessionRow[]): ReadonlyMap<string, SessionStatus> {
  const marks = useReadMarks()
  return new Map(rows.map((row) => [row.key, sessionStatus(row, marks[row.key])]))
}

/** Call `listener` with every thread of the list of every session each time it is read; keeps the list live. Returns the stop. */
export function observeSessionThreads(listener: (threads: ThreadSummary[]) => void): () => void {
  const list = rowLists(ALL_SESSIONS)
  const deliver = () => {
    const rows = list.get()
    if (rows) listener(rows.flatMap((row) => (row.kind === "thread" ? [row.thread] : [])))
  }
  const unsubscribe = list.subscribe(deliver)
  const stopWatching = watchLists()
  list.load().catch(() => undefined)
  return () => {
    unsubscribe()
    stopWatching()
  }
}

// Actions

/** The thread of `row`: a thread row's own, an importable file imported now (registered to the user). */
export async function threadOfRow(row: SessionRow): Promise<ThreadSummary> {
  if (row.kind === "thread") return row.thread
  const thread = await importSession(row.session.sessionId)
  invalidateLists()
  return thread
}

/**
 * The thread of Pi session `sessionId`: a listed thread with that id or imported from that file, else the interactive file
 * imported now. Null when no interactive file has the id (a factory agent's session, contract legacy-session-transcript).
 */
export async function threadOfSession(sessionId: string): Promise<ThreadSummary | null> {
  const rows = await rowLists(ALL_SESSIONS).load()
  const isSession = (thread: ThreadSummary) => thread.threadId === sessionId || importedSessionId(thread) === sessionId
  const listed = rows.find((row) => row.kind === "thread" && isSession(row.thread))
  if (listed?.kind === "thread") return listed.thread
  try {
    const thread = await importSession(sessionId)
    invalidateLists()
    return thread
  } catch (cause) {
    if (cause instanceof ApiError && cause.status === NOT_FOUND) return null
    throw cause
  }
}

export async function pinSessionRow(row: SessionRow, pinned: boolean): Promise<void> {
  const thread = await threadOfRow(row)
  await pinThread(thread.threadId, pinned)
  invalidateLists()
}

export async function archiveSessionRow(row: SessionRow, archived: boolean): Promise<ThreadSummary> {
  const thread = await threadOfRow(row)
  await archiveThread(thread.threadId, archived)
  invalidateLists()
  return thread
}

/** Delete `row`'s thread; an importable file is imported first, so it leaves the lists while the file stays on disk. */
export async function deleteSessionRow(row: SessionRow): Promise<ThreadSummary> {
  const thread = await threadOfRow(row)
  await deleteThread(thread.threadId)
  invalidateLists()
  return thread
}

/** The whole transcript of `row`: a thread's (an imported one's history before it), or a file's read-only. */
export async function readSessionTranscript(row: SessionRow): Promise<Transcript> {
  if (row.kind === "importable") {
    const { items } = await fetchLegacySessionItems(row.session.sessionId)
    return { items, streaming: null, status: "idle", dialog: null }
  }
  const { threadId, imported, status } = row.thread
  const [items, history] = await Promise.all([
    fetchThreadItems(threadId),
    imported ? fetchThreadHistory(threadId).then((read) => read.items) : [],
  ])
  return loadThreadState(threadId, items, status, [], history).transcript
}

/** Threads whose transcripts match `query`, none for a blank query. */
export async function searchSessionThreads(query: string, signal?: AbortSignal): Promise<ThreadSearchResult[]> {
  const trimmed = query.trim()
  return trimmed ? searchThreads(trimmed, signal) : []
}
