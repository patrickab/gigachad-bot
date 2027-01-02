// A thread's workspace preview in the agent tab: its tab in the file panel, the buttons and key that open it, and its view as the app.
"use client"

import { Eye } from "lucide-react"
import { useCallback, useMemo, useState, type ReactNode } from "react"
import { useTabActive } from "@/contexts/TabContext"
import { IconButton } from "@/components/ui/IconButton"
import { PanelLauncher, usePanelView, useRevealPanelTab } from "@/features/editor/FilePanel"
import { previewPageUrl, usePreviewControl, useWorkspacePreview, type PreviewControl } from "@/features/threads/useWorkspacePreview"
import { useAsyncAction } from "@/hooks/useAsyncAction"
import { usePlainKeys } from "@/hooks/usePlainKeys"
import type { WorkspacePreview } from "@/lib/domain/threads"
import { PANEL_BUTTON_CLASS } from "./BrowserPanel"
import { PreviewAppView } from "./PreviewAppView"
import { PreviewBody, type PreviewActions } from "@/features/threads/PreviewBody"
import { PREVIEW_TAB_ID, PreviewTab } from "./ThreadPreviewPanel"
import type { BrowserView, PageButton } from "./useThreadBrowser"

/** Whether the panel is there: also while the user's start is under way or failed. */
function isPanelOpen(preview: WorkspacePreview, control: PreviewControl): boolean {
  return (preview.state !== "stopped" && !control.isClosed) || control.isStarting || control.error !== ""
}

function ThreadPreviewTab({ threadId, control, onPicked }: { threadId: string; control: PreviewControl; onPicked: PreviewActions["onPicked"] }) {
  const isActive = useTabActive()
  const [isAppOpen, setAppOpen] = useState(false)
  const { preview } = useWorkspacePreview(threadId, isActive && !control.isClosed)
  if (!preview || !isPanelOpen(preview, control)) return null
  const shown = preview.url !== null && control.pageUrl !== null ? { ...preview, url: control.pageUrl } : preview
  const isAppShown = isAppOpen && preview.app && isActive
  const actions: PreviewActions = {
    start: control.start,
    isStarting: control.isStarting,
    replaceData: control.replaceData,
    isReplacingData: control.isReplacingData,
    error: control.error,
    close: control.stop,
    revealKey: control.openCount > 0 ? String(control.openCount) : null,
    pageCopy: control.pageCopy,
    openApp: preview.app ? () => setAppOpen(true) : null,
    onPicked,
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

/** The preview's lasting tab and its key `p`, which start it while it is closed. The key also hides it, and it runs on. */
function PreviewLauncher({ threadId, control }: { threadId: string; control: PreviewControl }) {
  const { preview } = useWorkspacePreview(threadId, false)
  const startClosed = () => {
    if (preview && !isPanelOpen(preview, control)) control.start()
  }
  const { toggle } = usePanelView(PREVIEW_TAB_ID, startClosed)
  usePlainKeys({ p: preview ? toggle : undefined })
  if (!preview) return null
  return <PanelLauncher id={PREVIEW_TAB_ID} label="Preview" icon={Eye} place="preview" onOpen={startClosed} />
}

function PreviewButton({ threadId, control }: { threadId: string; control: PreviewControl }) {
  const { preview } = useWorkspacePreview(threadId, false)
  const { open } = usePanelView(PREVIEW_TAB_ID, control.start)
  if (!preview) return null
  return <IconButton icon={Eye} label="Open preview" onClick={open} disabled={control.isStarting} />
}

/** Opens the page the agent's browser shows in the user's own preview, with its state where that can be read; nothing for a page that is not the preview's. */
function OpenPageButton({ threadId, control, agentPage, readPage }: { threadId: string; control: PreviewControl; agentPage: string; readPage: BrowserView["readPage"] }) {
  const { preview } = useWorkspacePreview(threadId, false)
  const revealPanelTab = useRevealPanelTab()
  const url = preview ? previewPageUrl(preview, agentPage) : null
  const { openPage } = control
  const openCopy = useCallback(async () => {
    if (!preview || url === null) return
    const page = await readPage()
    const copyUrl = page && previewPageUrl(preview, page.url)
    if (page && copyUrl) openPage(copyUrl, page.session)
    else openPage(url)
    revealPanelTab(PREVIEW_TAB_ID, "user")
  }, [preview, url, readPage, openPage, revealPanelTab])
  const { run, pending } = useAsyncAction(openCopy, "Could not open the page")
  if (url === null) return null
  return <button type="button" onClick={() => void run()} disabled={pending || control.isStarting} className={PANEL_BUTTON_CLASS}>Open this page</button>
}

export interface ThreadPreview {
  /** For the file panel: the pinned tab, its launcher and, while open, the whole-window view. */
  panel: ReactNode
  /** For the composer row. */
  button: ReactNode
  /** For the agent's browser panel. */
  pageButton: PageButton
}

/** The thread's preview; every part shows nothing for a thread without one. `onPicked` stays the same between renders. */
export function useThreadPreview(threadId: string, onPicked: PreviewActions["onPicked"]): ThreadPreview {
  const control = usePreviewControl(threadId)
  return useMemo(() => ({
    panel: <>
      <PreviewLauncher threadId={threadId} control={control} />
      <ThreadPreviewTab threadId={threadId} control={control} onPicked={onPicked} />
    </>,
    button: <PreviewButton threadId={threadId} control={control} />,
    pageButton: (agentPage, readPage) => <OpenPageButton threadId={threadId} control={control} agentPage={agentPage} readPage={readPage} />,
  }), [threadId, control, onPicked])
}
