// A thread's workspace for desktop and phone: its state kept current, what that state is called, and the actions it allows.
// Imports no component, so that the phone loads it without the desktop's popover.
import { useEffect, useMemo } from "react"
import type { StatusTone } from "@/components/ui/StatusDot"
import { useTabActive } from "@/contexts/TabContext"
import { usePageVisible, usePolling } from "@/hooks/usePolling"
import { useQuietResource, useQuietResourceFamily, useResourceOnMount } from "@/hooks/useResource"
import { briefingsResource, holdsUnmergedWork, landThreadWorkspace, reviewThreadWorkspace, threadWorkspaceResource, unmergedThreadsResource, watchBriefings, watchThreadWorkspace, type WorkspaceJob } from "@/lib/client"
import type { Briefing, ThreadWorkspace, ThreadWorkspaceState } from "@/lib/domain/threads"

/** The thread's workspace and preview, kept current while in view; null until read, `error` when the first read failed. */
export function useThreadWorkspaceState(threadId: string): { state: ThreadWorkspaceState | null; error: string | null } {
  const { value, error } = useResourceOnMount(threadWorkspaceResource(threadId))
  useWatchedThreadWorkspace(threadId)
  return { state: value ?? null, error: value ? null : error }
}

/** Keeps the thread's workspace current while the caller is mounted and in view. */
export function useWatchedThreadWorkspace(threadId: string): void {
  const isPageVisible = usePageVisible()
  const isTabActive = useTabActive()
  const isInView = isPageVisible && isTabActive

  useEffect(() => {
    if (!isInView) return
    return watchThreadWorkspace(threadId)
  }, [threadId, isInView])
}

const UNMERGED_POLL_MS = 30_000
const NO_THREADS: string[] = []

/** The threads whose workspace holds work not merged yet, kept current while the page is visible. */
export function useUnmergedThreads(): ReadonlySet<string> {
  usePolling((signal) => unmergedThreadsResource.load(signal).catch(() => {}), { intervalMs: UNMERGED_POLL_MS })
  const threadIds = useQuietResource(unmergedThreadsResource, false) ?? NO_THREADS
  return useMemo(() => new Set(threadIds), [threadIds])
}

/** The newest report of each session by thread, kept current while `isActive` and the page is visible; undefined until read. */
export function useBriefings(isActive = true): Readonly<Record<string, Briefing>> | undefined {
  const isInSight = usePageVisible() && isActive
  const briefings = useQuietResource(briefingsResource, false)
  useEffect(() => isInSight ? watchBriefings() : undefined, [isInSight])
  return briefings
}

/** What to tell the user before the thread is archived or deleted, null without unmerged work. */
export async function unmergedWarning(threadId: string, title: string, action: "archive" | "delete"): Promise<string | null> {
  if (!await holdsUnmergedWork(threadId)) return null
  const branch = threadWorkspaceResource(threadId).get()?.workspace?.branch
  return `“${title}” has unmerged changes. They stay on ${branch ? `the branch ${branch}` : "its branch"}, but the session ${action === "archive" ? "leaves the inbox" : "cannot be restored"}.`
}

/** The review or merge of `workspace` under way or due; null for a fix, which is its agent's turn. */
export function workspaceJob({ state, follow_up: followUp }: ThreadWorkspace): WorkspaceJob | null {
  if (state === "reviewing") return "Reviewing"
  if (state === "landing") return "Merging"
  return followUp?.kind === "merge" ? "Merge scheduled" : null
}

/** The workspaces of `threadIds` that `useWatchedThreadWorkspace` holds, by thread; reads nothing itself. */
export function useHeldWorkspaces(threadIds: readonly string[]): ReadonlyMap<string, ThreadWorkspace> {
  const states = useQuietResourceFamily(threadWorkspaceResource, threadIds, false)
  return new Map(Object.entries(states).flatMap(([threadId, { workspace }]) => workspace ? [[threadId, workspace] as const] : []))
}

export type WorkspaceAction = "review" | "merge"
type FullRun = NonNullable<ThreadWorkspace["full_run"]>

export const ACTION_REQUESTS: Record<WorkspaceAction, (threadId: string) => Promise<ThreadWorkspaceState>> = {
  review: reviewThreadWorkspace,
  merge: landThreadWorkspace,
}

export const ACTION_LABELS: Record<WorkspaceAction, string> = { review: "Review, fix & merge", merge: "Merge now" }

/** Why a landing failed, by the factory's reason. */
export const LANDING_FAILURES: Record<string, string> = {
  conflict: "conflicts with the target",
  gates: "the gates failed",
  message: "no commit message",
  empty: "nothing to merge",
  moved: "the target moved",
  failed: "the landing failed",
}

interface WorkspaceStatus {
  label: string
  tone: StatusTone
}

const FULL_RUN_STATUS: Record<FullRun["state"], WorkspaceStatus> = {
  running: { label: "merged, full run running", tone: "active" },
  passed: { label: "merged, full run passed", tone: "done" },
  failed: { label: "merged, full run failed", tone: "error" },
  error: { label: "merged, full run could not run", tone: "attention" },
}

/** The one thing the user must know first. */
export function workspaceStatus(workspace: ThreadWorkspace): WorkspaceStatus {
  if (workspace.follow_up) return workspace.follow_up.kind === "merge" ? { label: "merge scheduled", tone: "landing" } : { label: "fixing merge", tone: "active" }
  switch (workspace.state) {
    case "landed": return workspace.full_run ? FULL_RUN_STATUS[workspace.full_run.state] : { label: "merged", tone: "done" }
    case "released": return { label: "parked", tone: "idle" }
    case "landing": return { label: "merging", tone: "landing" }
    case "reviewing": return { label: "reviewing", tone: "landing" }
    case "conflict": return { label: "conflict", tone: "error" }
    case "open": return openWorkspaceStatus(workspace)
  }
}

function openWorkspaceStatus(workspace: ThreadWorkspace): WorkspaceStatus {
  const { last_land: lastLanding, review } = workspace
  if (lastLanding && !lastLanding.ok) return { label: "merge failed", tone: "error" }
  if (review?.state === "done") return review.verdict === "approve" ? { label: "approved", tone: "ready" } : { label: "changes requested", tone: "attention" }
  if (workspace.behind > 0) return { label: `${workspace.behind} behind`, tone: "idle" }
  return { label: "open", tone: "idle" }
}

/** The actions the factory accepts now. */
export function offeredActions(workspace: ThreadWorkspace): WorkspaceAction[] {
  if (workspace.follow_up) return []
  if (workspace.state === "open") return ["review", "merge"]
  if (workspace.state === "conflict") return ["merge"]
  return []
}
