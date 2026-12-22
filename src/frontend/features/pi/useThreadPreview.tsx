// A thread's workspace preview in the Pi tab (contract thread-workspaces): the pinned `Preview` panel and "open as app".
// - Reads the thread's shared workspace state (`features/threads/threadWorkspace.ts`) and adds no poll of its own; a thread
//   without a workspace, whose repo has no preview or whose workspace ended shows nothing
// - Selecting keeps the preview warm (the backend runs the two most recently selected per repo): the tab coming to the front
//   selects it once per activation, a background tab never does; every answer is `set` on the shared resource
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
