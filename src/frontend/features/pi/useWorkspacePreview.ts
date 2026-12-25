// The preview of a thread's workspace and what keeps it running (contract thread-workspaces), for the desktop's Pi tab and the phone.
// - Reads the thread's shared workspace state (`features/threads/threadWorkspace.ts`) and adds no poll of its own; a thread
//   without a workspace, whose repo has no preview or whose workspace ended has none
// - Only the user (`usePreviewControl`) and the agent (its browser opening the preview's address) start a preview, never its mere
//   view. While a running one is in view it is kept every `KEEP_ALIVE_MS` and on the page's return, else the backend stops it as
//   idle. Every answer is `set` on the shared resource
"use client"

import { useCallback, useEffect, useMemo, useState } from "react"
import { useThreadWorkspaceState } from "@/features/threads/threadWorkspace"
import { useAsyncAction } from "@/hooks/useAsyncAction"
import { keepThreadPreview, selectThreadPreview, stopThreadPreview, threadWorkspaceResource } from "@/lib/client"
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

/** Keep the preview while the user has it in view, so the backend does not stop it as idle. */
function useKeepAlive(isKept: boolean, keep: () => void): void {
  useEffect(() => {
    if (!isKept) return
    const keepInView = () => { if (document.visibilityState === "visible") keep() }
    const timer = setInterval(keepInView, KEEP_ALIVE_MS)
    document.addEventListener("visibilitychange", keepInView)
    return () => {
      clearInterval(timer)
      document.removeEventListener("visibilitychange", keepInView)
    }
  }, [isKept, keep])
}

export interface PreviewControl extends PreviewStart {
  stop: () => void
  /** How often the user opened the preview here. */
  openCount: number
}

/** Starting and stopping the thread's preview for the user. */
export function usePreviewControl(threadId: string): PreviewControl {
  const [openCount, setOpenCount] = useState(0)
  const selectPreview = useCallback(async () => {
    threadWorkspaceResource(threadId).set(await selectThreadPreview(threadId))
  }, [threadId])
  const stopPreview = useCallback(async () => {
    threadWorkspaceResource(threadId).set(await stopThreadPreview(threadId))
  }, [threadId])
  const { run: runSelection, pending: isStarting, error: startError, setError: setStartError } = useAsyncAction(selectPreview, "Could not start the preview")
  const { run: runStop, error: stopError } = useAsyncAction(stopPreview, "Could not stop the preview")
  const start = useCallback(() => {
    setOpenCount((count) => count + 1)
    void runSelection()
  }, [runSelection])
  const stop = useCallback(() => {
    setStartError("")
    void runStop()
  }, [runStop, setStartError])
  const error = startError || stopError
  return useMemo(() => ({ start, stop, isStarting, error, openCount }), [start, stop, isStarting, error, openCount])
}

/** The thread's preview, kept running while `isInView`; undefined until the workspace is read (`readError` says why that failed), null when there is none. */
export function useWorkspacePreview(threadId: string, isInView: boolean): { preview: WorkspacePreview | null | undefined; readError: string | null } {
  const { state, error: readError } = useThreadWorkspaceState(threadId)
  const keep = useCallback(() => {
    // A failed keep is no news to the user: the next one comes, and the poll shows a stopped preview.
    keepThreadPreview(threadId).then((answer) => threadWorkspaceResource(threadId).set(answer), () => {})
  }, [threadId])
  const preview = isOpenWorkspace(state?.workspace) ? state?.preview : state ? null : undefined
  useKeepAlive(isInView && (preview?.state === "ready" || preview?.state === "starting"), keep)
  return { preview, readError }
}
