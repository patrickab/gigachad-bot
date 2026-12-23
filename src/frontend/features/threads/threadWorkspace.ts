// React binding of a thread's workspace and preview (`@/lib/client`'s `state/threadWorkspace.ts`, contract thread-workspaces).
// - Every caller of a thread shares one read and one poll; the poll runs while a caller is mounted and the page is visible
// - Mutations answer the whole state: callers `threadWorkspaceResource(threadId).set(answer)` so every reader sees it at once
import { useEffect, useSyncExternalStore } from "react"
import { threadWorkspaceResource, watchThreadWorkspace } from "@/lib/client"
import type { ThreadWorkspaceState } from "@/lib/domain/threads"
import { useResourceOnMount } from "@/hooks/useResource"

function subscribeVisibility(onChange: () => void): () => void {
  document.addEventListener("visibilitychange", onChange)
  return () => document.removeEventListener("visibilitychange", onChange)
}

const isPageVisible = () => document.visibilityState === "visible"

/** The thread's workspace and preview, null until read (`error` says why when the first read failed). */
export function useThreadWorkspaceState(threadId: string): { state: ThreadWorkspaceState | null; error: string | null } {
  const { value, error } = useResourceOnMount(threadWorkspaceResource(threadId))
  const isVisible = useSyncExternalStore(subscribeVisibility, isPageVisible, () => true)

  useEffect(() => {
    if (!isVisible) return
    return watchThreadWorkspace(threadId)
  }, [threadId, isVisible])

  return { state: value ?? null, error }
}
