// A thread's workspace preview in the Pi tab (contract thread-workspaces): the pinned `Preview` panel, its open button and "open as app".
// - `useWorkspacePreview.ts` reads the preview, keeps a running one in view and starts and stops it. The panel is there while the
//   preview is not stopped; closing it stops the preview
// - `PiTab.tsx`'s `ThreadTab` puts `panel` into `ThreadView`'s `aside` and `openButton` into the composer's leading row; the
//   whole-window view is a portal of the same node
"use client"

import { MonitorPlay } from "lucide-react"
import { useMemo, useState, type ReactNode } from "react"
import { IconButton } from "@/components/ui/IconButton"
import { useTabActive } from "@/contexts/TabContext"
import type { WorkspacePreview } from "@/lib/domain/threads"
import { PreviewAppView } from "./PreviewAppView"
import { PreviewBody, type PreviewActions } from "./PreviewBody"
import { PreviewTab } from "./ThreadPreviewPanel"
import { usePreviewControl, useWorkspacePreview, type PreviewControl } from "./useWorkspacePreview"

export interface ThreadPreview {
  /** The preview's pinned tab and, while open, its whole-window view; renders nothing for a thread without a preview. */
  panel: ReactNode
  /** Opens the preview while it is closed. */
  openButton: ReactNode
}

/** Whether the panel is there: the preview runs, failed, or is being opened by the user. */
function isPanelOpen(preview: WorkspacePreview, control: PreviewControl): boolean {
  return preview.state !== "stopped" || control.isStarting || control.error !== ""
}

function ThreadPreviewTab({ threadId, control }: { threadId: string; control: PreviewControl }) {
  const isActive = useTabActive()
  const [isAppOpen, setAppOpen] = useState(false)
  const { preview } = useWorkspacePreview(threadId, isActive)
  if (!preview || !isPanelOpen(preview, control)) return null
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
  const { preview } = useWorkspacePreview(threadId, false)
  if (!preview || isPanelOpen(preview, control)) return null
  return <IconButton icon={MonitorPlay} label="Open the preview" onClick={control.start} />
}

export function useThreadPreview(threadId: string): ThreadPreview {
  const control = usePreviewControl(threadId)
  const panel = useMemo(() => <ThreadPreviewTab threadId={threadId} control={control} />, [threadId, control])
  const openButton = useMemo(() => <OpenPreviewButton threadId={threadId} control={control} />, [threadId, control])
  return { panel, openButton }
}
