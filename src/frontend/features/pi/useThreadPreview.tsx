// A thread's workspace preview in the Pi tab (contract thread-workspaces): the pinned `Preview` panel and "open as app".
// - Reads the thread's shared workspace state (`features/threads/threadWorkspace.ts`) and adds no poll of its own; a thread
//   without a workspace, whose repo has no preview or whose workspace ended shows nothing
// - Selecting keeps the preview warm (the backend runs the two most recently selected per repo and stops one not selected for
//   15 minutes): the tab coming to the front selects it, and again every `KEEP_ALIVE_MS` and on the page's return while it is in
//   view, unless the preview failed (a selection would restart it). A background tab or hidden page never does; every answer is `set` on the shared resource
// - `PiTab.tsx`'s `ThreadTab` puts `panel` into `ThreadView`'s `aside`; the whole-window view is a portal of the same node
"use client"

import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react"
import { useTabActive } from "@/contexts/TabContext"
import { useThreadWorkspaceState } from "@/features/threads/threadWorkspace"
import { useAsyncAction } from "@/hooks/useAsyncAction"
import { selectThreadPreview, threadWorkspaceResource } from "@/lib/client"
import type { ThreadWorkspace } from "@/lib/domain/threads"
import { PreviewAppView } from "./PreviewAppView"
import { PreviewBody, PreviewTab, type PreviewActions } from "./ThreadPreviewPanel"

/** Well below the backend's `IDLE_SECONDS`, so a preview in view never counts as idle. */
export const KEEP_ALIVE_MS = 5 * 60_000

export interface ThreadPreview {
  /** The preview's pinned tab and, while open, its whole-window view; renders nothing for a thread without a preview. */
  panel: ReactNode
}

function isOpenWorkspace(workspace: ThreadWorkspace | null | undefined): boolean {
  return !!workspace && workspace.state !== "landed" && workspace.state !== "released"
}

/** Select the thread's preview: `select` runs once each time the tab comes to the front while the workspace is open. */
function useSelectOnActivation(threadId: string, isWorkspaceOpen: boolean, select: () => void): void {
  const isActive = useTabActive()
  // The thread selected in the current activation, null while the tab is in the background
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

function ThreadPreviewTab({ threadId }: { threadId: string }) {
  const { state } = useThreadWorkspaceState(threadId)
  const isActive = useTabActive()
  const [isAppOpen, setAppOpen] = useState(false)
  const selectPreview = useCallback(async () => {
    threadWorkspaceResource(threadId).set(await selectThreadPreview(threadId))
  }, [threadId])
  const selection = useAsyncAction(selectPreview, "Could not start the preview")
  const { run: runSelection } = selection
  const select = useCallback(() => void runSelection(), [runSelection])
  const isWorkspaceOpen = isOpenWorkspace(state?.workspace)
  useSelectOnActivation(threadId, isWorkspaceOpen, select)

  const preview = state?.preview
  useKeepAlive(isActive && isWorkspaceOpen && !!preview && preview.state !== "failed", select)
  if (!isWorkspaceOpen || !preview) return null
  const isAppShown = isAppOpen && preview.app && isActive
  const actions: PreviewActions = {
    start: select,
    isStarting: selection.pending,
    error: selection.error,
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

export function useThreadPreview(threadId: string): ThreadPreview {
  const panel = useMemo(() => <ThreadPreviewTab threadId={threadId} />, [threadId])
  return { panel }
}
