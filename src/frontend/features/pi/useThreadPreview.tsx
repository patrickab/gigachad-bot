// A thread's workspace preview in the Pi tab (contract thread-workspaces): the pinned `Preview` panel, its button in the file panel's bar and "open as app".
// - `useWorkspacePreview.ts` reads the preview, keeps a running one in view and starts and stops it. The panel is there while the
//   preview is not stopped; closing it stops the preview
// - `PiTab.tsx`'s `ThreadTab` puts it into `ThreadView`'s `aside`; the whole-window view is a portal of the same node
"use client"

import { Eye } from "lucide-react"
import { useMemo, useState, type ReactNode } from "react"
import { useTabActive } from "@/contexts/TabContext"
import { PanelLauncher } from "@/features/editor/FilePanel"
import type { WorkspacePreview } from "@/lib/domain/threads"
import { PreviewAppView } from "./PreviewAppView"
import { PreviewBody, type PreviewActions } from "./PreviewBody"
import { PREVIEW_TAB_ID, PreviewTab } from "./ThreadPreviewPanel"
import { usePreviewControl, useWorkspacePreview, type PreviewControl } from "./useWorkspacePreview"

/** In the file panel's bar after the browser (1). */
const PREVIEW_LAUNCHER_ORDER = 2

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

/** The preview's button in the file panel's bar, for a thread that has one. A click starts it while it is closed. */
function PreviewLauncher({ threadId, control }: { threadId: string; control: PreviewControl }) {
  const { preview } = useWorkspacePreview(threadId, false)
  if (!preview) return null
  const startClosed = () => {
    if (!isPanelOpen(preview, control)) control.start()
  }
  return <PanelLauncher id={PREVIEW_TAB_ID} label="Preview" icon={Eye} order={PREVIEW_LAUNCHER_ORDER} onOpen={startClosed} />
}

/** The preview for the file panel: its pinned tab and, while open, its whole-window view, and its button. Nothing for a thread without a preview. */
export function useThreadPreview(threadId: string): ReactNode {
  const control = usePreviewControl(threadId)
  return useMemo(() => <>
    <PreviewLauncher threadId={threadId} control={control} />
    <ThreadPreviewTab threadId={threadId} control={control} />
  </>, [threadId, control])
}
