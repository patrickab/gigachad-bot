// React bindings of the Pi session lists (`@/lib/client`'s `state/sessionRows.ts`): the merged rows of a filter, kept live
// while mounted, and each row's dot with its unread mark.
import { useEffect, useSyncExternalStore } from "react"
import {
  currentReadMarks, IDLE_SESSION_STATUS, sessionRowList, sessionStatus, subscribeReadMarks, watchSessionRows,
  type SessionRow, type SessionStatus, type ThreadListFilter,
} from "@/lib/client"
import { useResource } from "./useResource"

const NO_ROWS: SessionRow[] = []

function useReadMarks(): Record<string, string> {
  return useSyncExternalStore(subscribeReadMarks, currentReadMarks, currentReadMarks)
}

/** The merged rows of `filter`, newest first, kept live. */
export function useSessionRows(filter: ThreadListFilter = {}): { rows: SessionRow[]; loading: boolean; error: string | null } {
  const { value, error } = useResource(sessionRowList(filter))
  useEffect(watchSessionRows, [])
  return { rows: value ?? NO_ROWS, loading: value === undefined && error === null, error }
}

/** The dot of thread `threadId` from the list of every session, idle and read for null or a thread not listed. */
export function useThreadSessionStatus(threadId: string | null): SessionStatus {
  const { rows } = useSessionRows()
  const marks = useReadMarks()
  const row = threadId === null ? undefined : rows.find((candidate) => candidate.key === threadId)
  return row ? sessionStatus(row, marks[row.key]) : IDLE_SESSION_STATUS
}

/** The dot of every row in `rows`, keyed by row key. */
export function useSessionStatuses(rows: readonly SessionRow[]): ReadonlyMap<string, SessionStatus> {
  const marks = useReadMarks()
  return new Map(rows.map((row) => [row.key, sessionStatus(row, marks[row.key])]))
}
