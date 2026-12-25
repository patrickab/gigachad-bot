// The preview of a thread's workspace and what keeps it running (contract thread-workspaces), for the desktop's Pi tab and the phone.
// - Reads the thread's shared workspace state (`features/threads/threadWorkspace.ts`) and adds no poll of its own; a thread
//   without a workspace, whose repo has no preview or whose workspace ended has none
// - Selecting keeps the preview warm (the backend runs the two most recently selected per repo and stops one not selected for
//   15 minutes): coming into view selects it, and again every `KEEP_ALIVE_MS` and on the page's return while it is in
//   view, unless the preview failed (a selection would restart it). Out of view or on a hidden page it never does; every answer is `set` on the shared resource
"use client"

import { useCallback, useEffect, useRef } from "react"
import { useThreadWorkspaceState } from "@/features/threads/threadWorkspace"
import { useAsyncAction } from "@/hooks/useAsyncAction"
import { selectThreadPreview, threadWorkspaceResource } from "@/lib/client"
import type { ThreadWorkspace, WorkspacePreview } from "@/lib/domain/threads"

/** Well below the backend's `IDLE_SECONDS`, so a preview in view never counts as idle. */
export const KEEP_ALIVE_MS = 5 * 60_000

export interface PreviewStart {
  /** Select the preview again, which starts it unless it runs. */
  start: () => void
  isStarting: boolean
  /** The last failed start, "" when none. */
  error: string
}

function isOpenWorkspace(workspace: ThreadWorkspace | null | undefined): boolean {
  return !!workspace && workspace.state !== "landed" && workspace.state !== "released"
}

/** Select the thread's preview: `select` runs once each time it comes into view while the workspace is open. */
function useSelectOnActivation(threadId: string, isActive: boolean, isWorkspaceOpen: boolean, select: () => void): void {
  // The thread selected in the current activation, null while out of view
  const selectedThreadId = useRef<string | null>(null)
  useEffect(() => {
    if (!isActive) {
      selectedThreadId.current = null
      return
    }
    if (!isWorkspaceOpen || selectedThreadId.current === threadId) return
    selectedThreadId.current = threadId
    select()
  }, [threadId, isActive, isWorkspaceOpen, select])
}

/** Select the preview again while the user has it in view, so the backend does not stop it as idle. */
function useKeepAlive(isKept: boolean, select: () => void): void {
  useEffect(() => {
    if (!isKept) return
    const selectInView = () => { if (document.visibilityState === "visible") select() }
    const timer = setInterval(selectInView, KEEP_ALIVE_MS)
    document.addEventListener("visibilitychange", selectInView)
    return () => {
      clearInterval(timer)
      document.removeEventListener("visibilitychange", selectInView)
    }
  }, [isKept, select])
}

/** The thread's preview, selected while `isActive`; undefined until the workspace is read (`readError` says why that failed), null when there is none. */
export function useWorkspacePreview(threadId: string, isActive: boolean): PreviewStart & { preview: WorkspacePreview | null | undefined; readError: string | null } {
  const { state, error: readError } = useThreadWorkspaceState(threadId)
  const selectPreview = useCallback(async () => {
    threadWorkspaceResource(threadId).set(await selectThreadPreview(threadId))
  }, [threadId])
  const { run, pending, error } = useAsyncAction(selectPreview, "Could not start the preview")
  const start = useCallback(() => void run(), [run])
  const isWorkspaceOpen = isOpenWorkspace(state?.workspace)
  useSelectOnActivation(threadId, isActive, isWorkspaceOpen, start)

  const preview = isWorkspaceOpen ? state?.preview : state ? null : undefined
  useKeepAlive(isActive && !!preview && preview.state !== "failed", start)
  return { preview, readError, start, isStarting: pending, error }
}
