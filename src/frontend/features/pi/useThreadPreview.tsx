// A thread's workspace preview in the Pi tab (contract thread-workspaces): the pinned `Preview` panel, its open button and "open as app".
// - Reads the thread's shared workspace state (`features/threads/threadWorkspace.ts`) and adds no poll of its own; a thread
//   without a workspace, whose repo has no preview or whose workspace ended shows nothing
// - Only the user (`openButton`) and the agent (its browser opening the preview's address) start a preview, never a tab coming to
//   the front. The panel is there while the preview is not stopped; closing it stops the preview
// - While a running preview's tab is in view it is kept every `KEEP_ALIVE_MS` and on the page's return, else the backend stops it as
//   idle. Every answer is `set` on the shared resource
// - `PiTab.tsx`'s `ThreadTab` puts `panel` into `ThreadView`'s `aside` and `openButton` into the composer's leading row; the
//   whole-window view is a portal of the same node
"use client"

import { MonitorPlay } from "lucide-react"
import { useCallback, useEffect, useMemo, useState, type ReactNode } from "react"
import { IconButton } from "@/components/ui/IconButton"
import { useTabActive } from "@/contexts/TabContext"
import { useThreadWorkspaceState } from "@/features/threads/threadWorkspace"
import { useAsyncAction } from "@/hooks/useAsyncAction"
import { keepThreadPreview, selectThreadPreview, stopThreadPreview, threadWorkspaceResource } from "@/lib/client"
import type { ThreadWorkspace, WorkspacePreview } from "@/lib/domain/threads"
import { PreviewAppView } from "./PreviewAppView"
import { PreviewBody, PreviewTab, type PreviewActions } from "./ThreadPreviewPanel"

/** Well below the backend's `IDLE_SECONDS`, so a preview in view never counts as idle. */
export const KEEP_ALIVE_MS = 5 * 60_000

export interface ThreadPreview {
  /** The preview's pinned tab and, while open, its whole-window view; renders nothing for a thread without a preview. */
  panel: ReactNode
  /** Opens the preview while it is closed. */
  openButton: ReactNode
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

interface PreviewControl {
  start: () => void
  stop: () => void
  isStarting: boolean
  error: string
  /** How often the user opened the preview here. */
  openCount: number
}

/** Starting and stopping the thread's preview for the user. */
function usePreviewControl(threadId: string): PreviewControl {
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

/** Whether the panel is there: the preview runs, failed, or is being opened by the user. */
function isPanelOpen(preview: WorkspacePreview, control: PreviewControl): boolean {
  return preview.state !== "stopped" || control.isStarting || control.error !== ""
}

function ThreadPreviewTab({ threadId, control }: { threadId: string; control: PreviewControl }) {
  const { state } = useThreadWorkspaceState(threadId)
  const isActive = useTabActive()
  const [isAppOpen, setAppOpen] = useState(false)
  const keep = useCallback(() => {
    // A failed keep is no news to the user: the next one comes, and the poll shows a stopped preview.
    keepThreadPreview(threadId).then((answer) => threadWorkspaceResource(threadId).set(answer), () => {})
  }, [threadId])
  const isWorkspaceOpen = isOpenWorkspace(state?.workspace)
  const preview = state?.preview
  const isRunning = preview?.state === "ready" || preview?.state === "starting"
  useKeepAlive(isActive && isWorkspaceOpen && isRunning, keep)
  if (!isWorkspaceOpen || !preview || !isPanelOpen(preview, control)) return null
  const isAppShown = isAppOpen && preview.app && isActive
  const actions: PreviewActions = {
    start: control.start,
    isStarting: control.isStarting,
    error: control.error,
    close: control.stop,
    revealKey: control.openCount > 0 ? String(control.openCount) : null,
    openApp: preview.app ? () => setAppOpen(true) : null,
  }
  return (
    <>
      <PreviewTab preview={preview} actions={actions} isShownAsApp={isAppShown} />
      {isAppShown && (
        <PreviewAppView url={preview.url} onReturn={() => setAppOpen(false)}>
          <PreviewBody preview={preview} actions={actions} />
        </PreviewAppView>
      )}
    </>
  )
}

function OpenPreviewButton({ threadId, control }: { threadId: string; control: PreviewControl }) {
  const { state } = useThreadWorkspaceState(threadId)
  const preview = state?.preview
  if (!isOpenWorkspace(state?.workspace) || !preview || isPanelOpen(preview, control)) return null
  return <IconButton icon={MonitorPlay} label="Open the preview" onClick={control.start} />
}

export function useThreadPreview(threadId: string): ThreadPreview {
  const control = usePreviewControl(threadId)
  const panel = useMemo(() => <ThreadPreviewTab threadId={threadId} control={control} />, [threadId, control])
  const openButton = useMemo(() => <OpenPreviewButton threadId={threadId} control={control} />, [threadId, control])
  return { panel, openButton }
}
