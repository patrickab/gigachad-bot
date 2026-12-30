// What a session needs from the user, for the sidebar's inbox.
import { useBriefings, useHeldWorkspaces, useUnmergedThreads, workspaceJob } from "@/features/threads/threadWorkspace"
import { mergeFailure } from "@/features/threads/mergeSteps"
import { useSessionRows, useSessionStatuses } from "@/features/threads/threadSessions"
import { useSupervisedWork } from "@/features/threads/useSupervisedWork"
import { IDLE_SESSION_STATUS, type SessionRow, type SessionStatus } from "@/lib/client"
import type { ThreadWorkspace } from "@/lib/domain/threads"

const INBOX_AGE_MS = 60 * 60_000

export const INBOX_GROUPS = ["Needs you", "Running", "Pinned", "Recent"] as const
export type InboxGroup = typeof INBOX_GROUPS[number]

// Reviews, merges, waves and subagents run without the user, so they count as running
export function inboxGroup({ waiting, failed, running, workspaceJob, mergeFailure, openDecisions, factoryWork, hasSubagents }: SessionStatus, pinned: boolean): InboxGroup {
  if (waiting) return "Needs you"
  if (running || workspaceJob) return "Running"
  if (failed || mergeFailure || openDecisions) return "Needs you"
  if (factoryWork || hasSubagents) return "Running"
  return pinned ? "Pinned" : "Recent"
}

export function needOf(status: SessionStatus, group: InboxGroup): string | null {
  if (group !== "Needs you") return null
  if (status.waiting) return "Waits for your answer"
  if (status.failed) return "The last turn failed"
  return status.mergeFailure ? `Merge failed: ${status.mergeFailure}` : null
}

export function workspaceStanding(workspace: ThreadWorkspace | null | undefined): Pick<SessionStatus, "workspaceJob" | "mergeFailure"> {
  return workspace ? { workspaceJob: workspaceJob(workspace) ?? undefined, mergeFailure: mergeFailure(workspace) ?? undefined } : {}
}

export function isInboxDue(row: SessionRow, { waiting, unread, running, workspaceJob, mergeFailure, openDecisions, factoryWork, hasSubagents }: SessionStatus, isUnmerged: boolean, now: number): boolean {
  const isUnderWay = running || workspaceJob !== undefined || factoryWork !== undefined || hasSubagents === true
  return row.pinned || waiting || unread || isUnderWay || mergeFailure !== undefined || Boolean(openDecisions) || isUnmerged || now - Date.parse(row.updatedAt) < INBOX_AGE_MS
}

/** Every session with its status, merges and factory work included. */
export function useInboxSessions() {
  const { rows: listed } = useSessionRows()
  const statuses = useSessionStatuses(listed)
  // Of every session, so one whose merge began in its tab is listed too
  const workspaces = useHeldWorkspaces(listed.map((row) => row.key).sort())
  const unmerged = useUnmergedThreads()
  const briefings = useBriefings()
  const factoryWorkOf = useSupervisedWork(listed.filter((row) => !row.thread.archived))
  const statusOf = (row: SessionRow): SessionStatus => ({ ...(statuses.get(row.key) ?? IDLE_SESSION_STATUS), ...workspaceStanding(workspaces.get(row.key)), factoryWork: factoryWorkOf(row), openDecisions: briefings?.[row.key]?.openDecisions })
  return { listed, statusOf, workspaces, unmerged }
}
