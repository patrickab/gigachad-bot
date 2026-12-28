// React bindings of the Pi session lists (`@/lib/client`'s `state/sessionRows.ts`): the rows of a filter, kept live
// while mounted, each row's dot with its unread mark and the match of a search by title and folder, shared by the
// desktop's Pi lists and the phone's sessions list.
// - A mark's `label` doubles as its rank in a group (`MARK_RANK`): renaming one changes which mark a group shows
import { useEffect, useState, useSyncExternalStore } from "react"
import type { StatusTone } from "@/components/ui/StatusDot"
import {
  currentReadMarks, IDLE_SESSION_STATUS, sessionRowList, sessionStatus, subagentThreadsResource, subscribeReadMarks, watchSessionRows,
  type SessionRow, type SessionStatus, type ThreadListFilter,
} from "@/lib/client"
import { usePolling } from "@/hooks/usePolling"
import { useQuietResource, useResourceOnMount } from "@/hooks/useResource"

const NO_ROWS: SessionRow[] = []

function useReadMarks(): Record<string, string> {
  return useSyncExternalStore(subscribeReadMarks, currentReadMarks, currentReadMarks)
}

/** The rows of `filter`, newest first, kept live. */
export function useSessionRows(filter: ThreadListFilter = {}): { rows: SessionRow[]; loading: boolean; error: string | null; retry: () => void } {
  const { value, error, retry } = useResourceOnMount(sessionRowList(filter))
  useEffect(watchSessionRows, [])
  return { rows: value ?? NO_ROWS, loading: value === undefined && error === null, error, retry }
}

/** The dot of thread `threadId` from the list of every session, idle and read for null or a thread not listed. */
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

/** A session's dot: its tone, whether only its ring shows, and its accessible name. */
export interface SessionStatusMark {
  tone: StatusTone
  hollow: boolean
  label: string
}

type MarkedStatus = Pick<SessionStatus, "running" | "waiting" | "unread"> & Partial<Pick<SessionStatus, "failed" | "cachedUntil" | "workspaceJob" | "mergeFailure" | "factoryWork" | "hasSubagents">>

/**
 * The dot of a session's state at `now`, null while idle, read and cold.
 *
 * - Waiting wins, then a review or merge of the session's work (yellow), running (pulsing) and failed
 * - Subagents at work after its turn count as running; a failed turn or merge still shows first, as it needs the user
 * - The session's waves count like its own work, but hide no failure of the session: both at once pulse in turns
 * - Otherwise filled means unread, hollow read; green means ready: the prompt cache is warm, so going on is cheap
 */
export function sessionStatusMark(status: MarkedStatus, now = Date.now()): SessionStatusMark | null {
  if (status.waiting) return { tone: "attention", hollow: false, label: "Waiting" }
  const { factoryWork } = status
  const isOwnWork = status.running || status.workspaceJob !== undefined
  if (factoryWork && (isOwnWork || !(status.failed || status.mergeFailure))) {
    const isMerging = factoryWork.merging || status.workspaceJob !== undefined
    const isRunning = factoryWork.building || status.running
    if (isMerging && isRunning) return { tone: "active-landing", hollow: false, label: "Running and merging" }
    if (factoryWork.merging) return { tone: "landing", hollow: false, label: "Merging waves" }
    if (!isOwnWork) return { tone: "active", hollow: false, label: "Running waves" }
  }
  if (status.workspaceJob) return { tone: "landing", hollow: false, label: status.workspaceJob }
  if (status.running) return { tone: "active", hollow: false, label: "Running" }
  if (status.failed) return { tone: "error", hollow: false, label: "Failed" }
  if (status.mergeFailure) return { tone: "error", hollow: false, label: "Merge failed" }
  if (status.hasSubagents) return { tone: "active", hollow: false, label: "Running subagents" }
  const ready = status.cachedUntil !== undefined && status.cachedUntil > now
  if (status.unread) return ready ? { tone: "done", hollow: false, label: "Unread, ready" } : { tone: "ready", hollow: false, label: "Unread" }
  return ready ? { tone: "done", hollow: true, label: "Ready" } : null
}

/** Rank of a mark for the one a group of sessions shows: what needs the user first. */
const MARK_RANK = ["Waiting", "Reviewing", "Merging", "Merge scheduled", "Running and merging", "Merging waves", "Running", "Running waves", "Running subagents", "Failed", "Merge failed", "Unread, ready", "Unread", "Ready"]

/** The most pressing mark of `statuses` at `now`, null when none has one. */
export function sessionGroupMark(statuses: readonly MarkedStatus[], now = Date.now()): SessionStatusMark | null {
  const marks = statuses.map((status) => sessionStatusMark(status, now)).filter((mark) => mark !== null)
  return marks.sort((left, right) => MARK_RANK.indexOf(left.label) - MARK_RANK.indexOf(right.label))[0] ?? null
}

/** The current time, moved on when the earliest of `untils` still ahead passes, so a warm cache turns cold on screen. */
export function useNowUntil(untils: readonly (number | undefined)[]): number {
  const [now, setNow] = useState(Date.now)
  const next = Math.min(...untils.filter((until): until is number => until !== undefined && until > now))
  useEffect(() => {
    if (!Number.isFinite(next)) return
    const timer = window.setTimeout(() => setNow(Date.now()), Math.min(next - Date.now() + 50, 2 ** 31 - 1))
    return () => window.clearTimeout(timer)
  }, [next])
  return now
}

const SUBAGENTS_POLL_MS = 10_000

/** The dot of every row in `rows`, keyed by row key, with the subagents at work read again while the page is visible. */
export function useSessionStatuses(rows: readonly SessionRow[]): ReadonlyMap<string, SessionStatus> {
  const marks = useReadMarks()
  usePolling((signal) => subagentThreadsResource.load(signal).catch(() => {}), { intervalMs: SUBAGENTS_POLL_MS })
  const withSubagents = useQuietResource(subagentThreadsResource, false)
  return new Map(rows.map((row) => [row.key, { ...sessionStatus(row, marks[row.key]), hasSubagents: withSubagents?.includes(row.key) ?? false }]))
}
