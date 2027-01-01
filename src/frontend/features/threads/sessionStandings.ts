// The whole status of sessions, with the review or merge of their work and the waves they started: what every list of the desktop shows.
import { IDLE_SESSION_STATUS, sessionStatus, subagentThreadsResource, threadWorkspaceResource, type SessionRow, type SessionStatus } from "@/lib/client"
import type { ThreadWorkspace } from "@/lib/domain/threads"
import { mergeFailure } from "./mergeSteps"
import { useSessionStatuses } from "./threadSessions"
import { useHeldWorkspaces, workspaceJob } from "./threadWorkspace"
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
