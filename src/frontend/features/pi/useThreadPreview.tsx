// A thread's workspace preview in the Pi tab (contract thread-workspaces): the pinned `Preview` panel, its tab in the file panel, its button in the composer row and "open as app".
// - `useWorkspacePreview.ts` reads the preview, keeps a running one in view and starts and stops it. The panel is there while the
//   preview is not stopped; closing it stops the preview, or only hides it while the agent's browser has it open
// - `pageButton` goes into the agent's browser panel: it opens the page the agent is on in this preview
// - `PiTab.tsx`'s `ThreadTab` puts `panel` into `ThreadView`'s `aside` and `button` beside the workspace's controls; the whole-window view is a portal of the same node
"use client"

import { Eye } from "lucide-react"
import { useMemo, useState, type ReactNode } from "react"
import { useTabActive } from "@/contexts/TabContext"
import { IconButton } from "@/components/ui/IconButton"
import { PanelLauncher, useFreePanelFront } from "@/features/editor/FilePanel"
import type { WorkspacePreview } from "@/lib/domain/threads"
import { PANEL_BUTTON_CLASS } from "./BrowserPanel"
import { PreviewAppView } from "./PreviewAppView"
import { PreviewBody, type PreviewActions } from "./PreviewBody"
import { PREVIEW_TAB_ID, PreviewTab } from "./ThreadPreviewPanel"
import { previewPageUrl, usePreviewControl, useWorkspacePreview, type PreviewControl } from "./useWorkspacePreview"

/** Among the file panel's lasting tabs after the browser (1). */
const PREVIEW_LAUNCHER_ORDER = 2

/** Whether the panel is there: the preview runs or failed and the user did not close it, or is being opened by the user. */
function isPanelOpen(preview: WorkspacePreview, control: PreviewControl): boolean {
  return (preview.state !== "stopped" && !control.isClosed) || control.isStarting || control.error !== ""
}

function ThreadPreviewTab({ threadId, control }: { threadId: string; control: PreviewControl }) {
  const isActive = useTabActive()
  const [isAppOpen, setAppOpen] = useState(false)
  const { preview } = useWorkspacePreview(threadId, isActive && !control.isClosed)
  if (!preview || !isPanelOpen(preview, control)) return null
  const shown = preview.url !== null && control.pageUrl !== null ? { ...preview, url: control.pageUrl } : preview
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
      <PreviewTab preview={shown} actions={actions} pageRound={control.pageRound} isShownAsApp={isAppShown} />
      {isAppShown && (
        <PreviewAppView url={shown.url} onReturn={() => setAppOpen(false)}>
          <PreviewBody preview={shown} actions={actions} />
        </PreviewAppView>
      )}
    </>
  )
}

/** The preview's tab in the file panel, for a thread that has one. A click starts it while it is closed. */
function PreviewLauncher({ threadId, control }: { threadId: string; control: PreviewControl }) {
  const { preview } = useWorkspacePreview(threadId, false)
  if (!preview) return null
  const startClosed = () => {
    if (!isPanelOpen(preview, control)) control.start()
  }
  return <PanelLauncher id={PREVIEW_TAB_ID} label="Preview" icon={Eye} order={PREVIEW_LAUNCHER_ORDER} onOpen={startClosed} />
}

/** Opens the preview in the file panel with one click, from any state: starts it unless it runs and brings its tab to the front. */
function PreviewButton({ threadId, control }: { threadId: string; control: PreviewControl }) {
  const { preview } = useWorkspacePreview(threadId, false)
  const freePanelFront = useFreePanelFront()
  if (!preview) return null
  const open = () => {
    freePanelFront()
    control.start()
  }
  return <IconButton icon={Eye} label="Open preview" onClick={open} disabled={control.isStarting} />
}

/** Opens the page the agent's browser shows in the user's own preview; nothing for a page that is not the preview's. */
function OpenPageButton({ threadId, control, agentPage }: { threadId: string; control: PreviewControl; agentPage: string }) {
  const { preview } = useWorkspacePreview(threadId, false)
  const freePanelFront = useFreePanelFront()
  const url = preview ? previewPageUrl(preview, agentPage) : null
  if (url === null) return null
  const open = () => {
    freePanelFront()
    control.openPage(url)
  }
  return <button type="button" onClick={open} disabled={control.isStarting} className={PANEL_BUTTON_CLASS}>Open this page</button>
}

export interface ThreadPreview {
  /** For the file panel: the pinned tab, its launcher and, while open, the whole-window view. */
  panel: ReactNode
  /** For the composer row. */
  button: ReactNode
  /** For the agent's browser panel, given the address of the page it shows. */
  pageButton: (agentPage: string) => ReactNode
}

/** The thread's preview; both parts show nothing for a thread without one. */
export function useThreadPreview(threadId: string): ThreadPreview {
  const control = usePreviewControl(threadId)
  return useMemo(() => ({
    panel: <>
      <PreviewLauncher threadId={threadId} control={control} />
      <ThreadPreviewTab threadId={threadId} control={control} />
    </>,
    button: <PreviewButton threadId={threadId} control={control} />,
    pageButton: (agentPage) => <OpenPageButton threadId={threadId} control={control} agentPage={agentPage} />,
  }), [threadId, control])
}
