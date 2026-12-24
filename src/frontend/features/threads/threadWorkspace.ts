// React binding of a thread's workspace and preview (`@/lib/client`'s `state/threadWorkspace.ts`, contract thread-workspaces).
// - Every caller of a thread shares one read and one poll; the poll runs while a caller is mounted, the page is visible and
//   its app tab is in front (always so outside a tab, e.g. the phone UI), and begins with a read when either returns
// - Mutations answer the whole state: callers `threadWorkspaceResource(threadId).set(answer)` so every reader sees it at once
import { useEffect } from "react"
import { useTabActive } from "@/contexts/TabContext"
import { usePageVisible } from "@/hooks/usePolling"
import { useResourceOnMount } from "@/hooks/useResource"
import { threadWorkspaceResource, watchThreadWorkspace } from "@/lib/client"
import type { ThreadWorkspaceState } from "@/lib/domain/threads"

/** The thread's workspace and preview, null until read (`error` says why when the first read failed). */
export function useThreadWorkspaceState(threadId: string): { state: ThreadWorkspaceState | null; error: string | null } {
  const { value, error } = useResourceOnMount(threadWorkspaceResource(threadId))
  const isPageVisible = usePageVisible()
  const isTabActive = useTabActive()
  const isInView = isPageVisible && isTabActive

  useEffect(() => {
    if (!isInView) return
    return watchThreadWorkspace(threadId)
  }, [threadId, isInView])

  return { state: value ?? null, error }
}
