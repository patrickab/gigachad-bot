// React binding of a thread's workspace and preview (`@/lib/client`'s `state/threadWorkspace.ts`, contract thread-workspaces).
// - Every caller of a thread shares one read and one poll; the poll runs while a caller is mounted, the page is visible and
//   its app tab is in front (always so outside a tab, e.g. the phone UI), and begins with a read when either returns
// - Mutations answer the whole state: callers `threadWorkspaceResource(threadId).set(answer)` so every reader sees it at once
import { useEffect } from "react"
import { useTabActive } from "@/contexts/TabContext"
import { usePageVisible } from "@/hooks/usePolling"
import { useResourceFamily, useResourceOnMount } from "@/hooks/useResource"
import { threadWorkspaceResource, watchThreadWorkspace, type WorkspaceJob } from "@/lib/client"
import type { ThreadWorkspace, ThreadWorkspaceState } from "@/lib/domain/threads"

/** The thread's workspace and preview, null until read (`error` says why when the first read failed). */
export function useThreadWorkspaceState(threadId: string): { state: ThreadWorkspaceState | null; error: string | null } {
  const { value, error } = useResourceOnMount(threadWorkspaceResource(threadId))
  useWatchedThreadWorkspace(threadId)
  return { state: value ?? null, error: value ? null : error }
}

/** Keeps the thread's workspace read and polled while the caller is mounted and in view. */
export function useWatchedThreadWorkspace(threadId: string): void {
  const isPageVisible = usePageVisible()
  const isTabActive = useTabActive()
  const isInView = isPageVisible && isTabActive

  useEffect(() => {
    if (!isInView) return
    return watchThreadWorkspace(threadId)
  }, [threadId, isInView])
}

/** The review or merge of `workspace` under way or due; null for a fix, which is its agent's turn. */
function workspaceJob({ state, follow_up: followUp }: ThreadWorkspace): WorkspaceJob | null {
  if (state === "reviewing") return "Reviewing"
  if (state === "landing") return "Merging"
  return followUp?.kind === "merge" ? "Merge scheduled" : null
}

/** The review or merge of each of `threadIds` that has one, from what `useWatchedThreadWorkspace` read; reads nothing itself. */
export function useWorkspaceJobs(threadIds: readonly string[]): ReadonlyMap<string, WorkspaceJob> {
  const states = useResourceFamily(null, threadWorkspaceResource, threadIds, false)
  return new Map(Object.entries(states).flatMap(([threadId, { workspace }]) => {
    const job = workspace && workspaceJob(workspace)
    return job ? [[threadId, job] as const] : []
  }))
}
