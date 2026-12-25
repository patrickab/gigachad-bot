// A thread's workspace preview in the Pi tab (contract thread-workspaces): the pinned `Preview` panel and "open as app".
// - `useWorkspacePreview` reads the preview and keeps it running while the tab is in front
// - `PiTab.tsx`'s `ThreadTab` puts `panel` into `ThreadView`'s `aside`; the whole-window view is a portal of the same node
"use client"

import { useMemo, useState, type ReactNode } from "react"
import { useTabActive } from "@/contexts/TabContext"
import { PreviewAppView } from "./PreviewAppView"
import { PreviewBody, type PreviewActions } from "./PreviewBody"
import { PreviewTab } from "./ThreadPreviewPanel"
import { useWorkspacePreview } from "./useWorkspacePreview"

export interface ThreadPreview {
  /** The preview's pinned tab and, while open, its whole-window view; renders nothing for a thread without a preview. */
  panel: ReactNode
}

function ThreadPreviewTab({ threadId }: { threadId: string }) {
  const isActive = useTabActive()
  const [isAppOpen, setAppOpen] = useState(false)
  const { preview, ...start } = useWorkspacePreview(threadId, isActive)
  if (!preview) return null
  const isAppShown = isAppOpen && preview.app && isActive
  const actions: PreviewActions = { ...start, openApp: preview.app ? () => setAppOpen(true) : null }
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
