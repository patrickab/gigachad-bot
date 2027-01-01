// The session lists of desktop and phone: their rows, kept live while mounted, each row's status dot, and the search by title and folder.
import { useEffect, useState } from "react"
import type { SessionState } from "@/components/ui/SessionDot"
import {
  sessionRowsResource, sessionStatus, subagentThreadsResource, watchSessionRows,
  type SessionRow, type SessionStatus,
} from "@/lib/client"
import { useSharedPolling } from "@/hooks/usePolling"
import { useQuietResource, useResourceOnMount } from "@/hooks/useResource"

const NO_ROWS: SessionRow[] = []

/** The rows of every session, newest first, kept live. */
export function useSessionRows(): { rows: SessionRow[]; loading: boolean; error: string | null; retry: () => void } {
  const { value, error, retry } = useResourceOnMount(sessionRowsResource)
  useEffect(watchSessionRows, [])
  return { rows: value ?? NO_ROWS, loading: value === undefined && error === null, error, retry }
}

/** Whether every word of `query` stands in the title or folder of `row`, ignoring case. */
export function isSessionNamed(row: SessionRow, query: string): boolean {
  const text = `${row.title} ${row.cwd}`.toLowerCase()
  return query.toLowerCase().split(/\s+/).every((word) => text.includes(word))
}

/** A session's dot: `state` decides its look, `label` says what exactly goes on. */
export interface SessionStatusMark {
  state: SessionState
  label: string
}

/** The most pressing first. */
const MARKS = {
  waiting: { state: "needsYou", label: "Waits for your answer" },
  failed: { state: "needsYou", label: "Failed" },
  mergeFailed: { state: "needsYou", label: "Merge failed" },
  unreadReady: { state: "done", label: "Done, unread, cache warm" },
  unread: { state: "done", label: "Done, unread" },
  reviewing: { state: "merging", label: "Reviewing" },
  merging: { state: "merging", label: "Merging" },
  mergingWaves: { state: "merging", label: "Merging waves" },
  runningAndMerging: { state: "merging", label: "Running and merging" },
  running: { state: "working", label: "Running" },
  runningWaves: { state: "working", label: "Running waves" },
  runningSubagents: { state: "working", label: "Running subagents" },
  mergeScheduled: { state: "pending", label: "Merge scheduled" },
  ready: { state: "done", label: "Done, cache warm" },
} satisfies Record<string, SessionStatusMark>

type MarkedStatus = Pick<SessionStatus, "running" | "waiting" | "unread"> & Partial<Pick<SessionStatus, "failed" | "cachedUntil" | "workspaceJob" | "mergeFailure" | "factoryWork" | "hasSubagents">>

/**
 * The dot of a session at `now`, null while idle, read and cold.
 *
 * - Waves the session started count like its own work, but hide no failure of the session
 * - Subagents still at work hide no failure either
 * - A warm prompt cache makes going on cheap
 */
export function sessionStatusMark(status: MarkedStatus, now = Date.now()): SessionStatusMark | null {
  if (status.waiting) return MARKS.waiting
  const { factoryWork, workspaceJob } = status
  const isLanding = workspaceJob === "Reviewing" || workspaceJob === "Merging"
  const isOwnWork = status.running || workspaceJob !== undefined
  if (factoryWork && (isOwnWork || !(status.failed || status.mergeFailure))) {
    const isMerging = factoryWork.merging || isLanding
    const isRunning = factoryWork.building || status.running
    if (isMerging && isRunning) return MARKS.runningAndMerging
    if (factoryWork.merging) return MARKS.mergingWaves
    if (!status.running) return MARKS.runningWaves
  }
  if (isLanding) return workspaceJob === "Reviewing" ? MARKS.reviewing : MARKS.merging
  if (status.running) return MARKS.running
  if (workspaceJob) return status.hasSubagents ? MARKS.runningSubagents : MARKS.mergeScheduled
  if (status.failed) return MARKS.failed
  if (status.mergeFailure) return MARKS.mergeFailed
  if (status.hasSubagents) return MARKS.runningSubagents
  const isCacheWarm = status.cachedUntil !== undefined && status.cachedUntil > now
  if (status.unread) return isCacheWarm ? MARKS.unreadReady : MARKS.unread
  return isCacheWarm ? MARKS.ready : null
}

/** The most pressing mark of `statuses`, null when none has one. What is done and read needs no sign on a group. */
export function sessionGroupMark(statuses: readonly MarkedStatus[]): SessionStatusMark | null {
  const marks = new Set(statuses.map((status) => sessionStatusMark(status)))
  return Object.values(MARKS).find((mark) => mark !== MARKS.ready && marks.has(mark)) ?? null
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
  useSharedPolling(loadSubagentThreads, SUBAGENTS_POLL_MS)
  const withSubagents = useQuietResource(subagentThreadsResource, false)
  return new Map(rows.map((row) => [row.key, { ...sessionStatus(row), hasSubagents: withSubagents?.includes(row.key) ?? false }]))
}
