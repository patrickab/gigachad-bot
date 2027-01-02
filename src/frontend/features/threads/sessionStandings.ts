// The whole status of sessions, with the review or merge of their work and the waves they started: what every session list shows.
import { IDLE_SESSION_STATUS, sessionStatus, subagentThreadsResource, threadWorkspaceResource, type SessionRow, type SessionStatus } from "@/lib/client"
import type { ThreadWorkspace } from "@/lib/domain/threads"
import { mergeFailure } from "./mergeSteps"
import { useSessionStatuses } from "./threadSessions"
import { useHeldWorkspaces, useUnmergedThreads, useWatchedThreadWorkspaces, workspaceJob } from "./threadWorkspace"
import { heldSupervisedWork, useHeldSupervisedWork, useSupervisedWorkReads } from "./useSupervisedWork"

function workspaceStanding(workspace: ThreadWorkspace | null | undefined): Pick<SessionStatus, "workspaceJob" | "mergeFailure"> {
  return workspace ? { workspaceJob: workspaceJob(workspace) ?? undefined, mergeFailure: mergeFailure(workspace) ?? undefined } : {}
}

interface SessionStandings {
  statusOf: (row: SessionRow) => SessionStatus
  /** Of `rows`, as far as held. */
  workspaces: ReadonlyMap<string, ThreadWorkspace>
}

/** Like `useSessionStandings`, for a list beside one that reads the factory: an own read draws it anew at each change of tab. */
export function useFollowedStandings(rows: readonly SessionRow[]): SessionStandings {
  const statuses = useSessionStatuses(rows)
  // Of every session, so one whose merge began in its tab is known too
  const workspaces = useHeldWorkspaces(rows.map((row) => row.key).sort())
  const factoryWorkOf = useHeldSupervisedWork()
  const statusOf = (row: SessionRow): SessionStatus => ({ ...(statuses.get(row.key) ?? IDLE_SESSION_STATUS), ...workspaceStanding(workspaces.get(row.key)), factoryWork: factoryWorkOf(row) })
  return { statusOf, workspaces }
}

/** Tells the status of each of `rows`, kept current. */
export function useSessionStandings(rows: readonly SessionRow[]): SessionStandings {
  useSupervisedWorkReads(rows.filter((row) => !row.thread.archived))
  return useFollowedStandings(rows)
}

/**
 * Whether the session's workspace has a review or merge to follow: only unmerged work has one.
 * A held one counts until its end is read, because merged work can leave the unmerged threads before that.
 */
export function hasMergeToFollow(status: SessionStatus, isUnmerged: boolean): boolean {
  return isUnmerged || status.workspaceJob !== undefined || status.mergeFailure !== undefined
}

/** Like `useSessionStandings`, for a page without the sidebar's inbox: it also keeps the reviews and merges of `rows` current. */
export function useWatchedStandings(rows: readonly SessionRow[]): SessionStandings {
  const standings = useSessionStandings(rows)
  const unmerged = useUnmergedThreads()
  const followed = rows.filter((row) => !row.thread.archived && hasMergeToFollow(standings.statusOf(row), unmerged.has(row.key)))
  useWatchedThreadWorkspaces(followed.map((row) => row.key))
  return standings
}

/** Tells the status of a session from what is already held; reads nothing itself. */
export function heldSessionStanding(): (row: SessionRow) => SessionStatus {
  const withSubagents = new Set(subagentThreadsResource.get())
  const factoryWorkOf = heldSupervisedWork()
  return (row) => ({
    ...sessionStatus(row),
    ...workspaceStanding(threadWorkspaceResource(row.key).get()?.workspace),
    factoryWork: factoryWorkOf(row),
    hasSubagents: withSubagents.has(row.key),
  })
}
