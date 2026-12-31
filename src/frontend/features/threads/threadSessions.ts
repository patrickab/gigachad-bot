// The session lists of desktop and phone: their rows, kept live while mounted, each row's status dot, and the search by title and folder.
import { useEffect, useState, useSyncExternalStore } from "react"
import type { StatusTone } from "@/components/ui/StatusDot"
import {
  currentReadMarks, IDLE_SESSION_STATUS, sessionRowsResource, sessionStatus, subagentThreadsResource, subscribeReadMarks, watchSessionRows,
  type SessionRow, type SessionStatus, type WorkspaceJob,
} from "@/lib/client"
import { useSharedPolling } from "@/hooks/usePolling"
import { useQuietResource, useResourceOnMount } from "@/hooks/useResource"

const NO_ROWS: SessionRow[] = []

function useReadMarks(): Record<string, string> {
  return useSyncExternalStore(subscribeReadMarks, currentReadMarks, currentReadMarks)
}

/** The rows of every session, newest first, kept live. */
export function useSessionRows(): { rows: SessionRow[]; loading: boolean; error: string | null; retry: () => void } {
  const { value, error, retry } = useResourceOnMount(sessionRowsResource)
  useEffect(watchSessionRows, [])
  return { rows: value ?? NO_ROWS, loading: value === undefined && error === null, error, retry }
}

/** The status of thread `threadId`, idle and read for null or a thread not listed. */
export function useThreadSessionStatus(threadId: string | null): SessionStatus {
  const { rows } = useSessionRows()
  const marks = useReadMarks()
  const row = threadId === null ? undefined : rows.find((candidate) => candidate.key === threadId)
  return row ? sessionStatus(row, marks[row.key]) : IDLE_SESSION_STATUS
}

/** Whether every word of `query` stands in the title or folder of `row`, ignoring case. */
export function isSessionNamed(row: SessionRow, query: string): boolean {
  const text = `${row.title} ${row.cwd}`.toLowerCase()
  return query.toLowerCase().split(/\s+/).every((word) => text.includes(word))
}

/** A session's dot. */
export interface SessionStatusMark {
  /** A group of sessions shows its mark with the lowest rank. */
  rank: number
  tone: StatusTone
  hollow: boolean
  label: string
}

const WORKSPACE_JOB_MARKS: Record<WorkspaceJob, SessionStatusMark> = {
  Reviewing: { rank: 1, tone: "landing", hollow: false, label: "Reviewing" },
  Merging: { rank: 2, tone: "landing", hollow: false, label: "Merging" },
  "Merge scheduled": { rank: 3, tone: "landing", hollow: false, label: "Merge scheduled" },
}

const MARKS = {
  waiting: { rank: 0, tone: "attention", hollow: false, label: "Waiting" },
  runningAndMerging: { rank: 4, tone: "active-landing", hollow: false, label: "Running and merging" },
  mergingWaves: { rank: 5, tone: "landing", hollow: false, label: "Merging waves" },
  running: { rank: 6, tone: "active", hollow: false, label: "Running" },
  runningWaves: { rank: 7, tone: "active", hollow: false, label: "Running waves" },
  runningSubagents: { rank: 8, tone: "active", hollow: false, label: "Running subagents" },
  failed: { rank: 9, tone: "error", hollow: false, label: "Failed" },
  mergeFailed: { rank: 10, tone: "error", hollow: false, label: "Merge failed" },
  unreadReady: { rank: 11, tone: "done", hollow: false, label: "Unread, ready" },
  unread: { rank: 12, tone: "ready", hollow: false, label: "Unread" },
  ready: { rank: 13, tone: "done", hollow: true, label: "Ready" },
} satisfies Record<string, SessionStatusMark>

type MarkedStatus = Pick<SessionStatus, "running" | "waiting" | "unread"> & Partial<Pick<SessionStatus, "failed" | "cachedUntil" | "workspaceJob" | "mergeFailure" | "factoryWork" | "hasSubagents">>

/**
 * The dot of a session at `now`, null while idle, read and cold.
 *
 * - Waves the session started count like its own work, but hide no failure of the session
 * - Subagents still at work hide no failure either
 * - Ready: the prompt cache is warm, so going on is cheap
 */
export function sessionStatusMark(status: MarkedStatus, now = Date.now()): SessionStatusMark | null {
  if (status.waiting) return MARKS.waiting
  const { factoryWork } = status
  const isOwnWork = status.running || status.workspaceJob !== undefined
  if (factoryWork && (isOwnWork || !(status.failed || status.mergeFailure))) {
    const isMerging = factoryWork.merging || status.workspaceJob !== undefined
    const isRunning = factoryWork.building || status.running
    if (isMerging && isRunning) return MARKS.runningAndMerging
    if (factoryWork.merging) return MARKS.mergingWaves
    if (!isOwnWork) return MARKS.runningWaves
  }
  if (status.workspaceJob) return WORKSPACE_JOB_MARKS[status.workspaceJob]
  if (status.running) return MARKS.running
  if (status.failed) return MARKS.failed
  if (status.mergeFailure) return MARKS.mergeFailed
  if (status.hasSubagents) return MARKS.runningSubagents
  const ready = status.cachedUntil !== undefined && status.cachedUntil > now
  if (status.unread) return ready ? MARKS.unreadReady : MARKS.unread
  return ready ? MARKS.ready : null
}

/** The most pressing mark of `statuses` at `now`, null when none has one. */
export function sessionGroupMark(statuses: readonly MarkedStatus[], now = Date.now()): SessionStatusMark | null {
  const marks = statuses.map((status) => sessionStatusMark(status, now)).filter((mark) => mark !== null)
  return marks.sort((left, right) => left.rank - right.rank)[0] ?? null
}

/** The longest delay a browser timer takes. */
const MAX_TIMEOUT_MS = 2 ** 31 - 1
/** Lets the timer fire after the moment it waits for, not just before. */
const TIMER_MARGIN_MS = 50

/** The current time in ms, updated when the earliest of `untils` still ahead passes. */
export function useNowUntil(untils: readonly (number | undefined)[]): number {
  const [now, setNow] = useState(Date.now)
  const next = Math.min(...untils.filter((until): until is number => until !== undefined && until > now))
  useEffect(() => {
    if (!Number.isFinite(next)) return
    const timer = window.setTimeout(() => setNow(Date.now()), Math.min(next - Date.now() + TIMER_MARGIN_MS, MAX_TIMEOUT_MS))
    return () => window.clearTimeout(timer)
  }, [next])
  return now
}

const SUBAGENTS_POLL_MS = 10_000
// Not `load`, which would join a request hanging on a dead connection for good
const loadSubagentThreads = () => subagentThreadsResource.reread()

/** The status of every row by its key, kept current while the page is visible. */
export function useSessionStatuses(rows: readonly SessionRow[]): ReadonlyMap<string, SessionStatus> {
  const marks = useReadMarks()
  useSharedPolling(loadSubagentThreads, SUBAGENTS_POLL_MS)
  const withSubagents = useQuietResource(subagentThreadsResource, false)
  return new Map(rows.map((row) => [row.key, { ...sessionStatus(row, marks[row.key]), hasSubagents: withSubagents?.includes(row.key) ?? false }]))
}
