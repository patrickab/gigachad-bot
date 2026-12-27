// A thread workspace's live preview as the `Preview` pinned tab of the tab's file panel (`PinnedPanel`, a portal),
// contract thread-workspaces.
// - Pure view: the preview comes from the thread's shared workspace state, `actions` start it again and open it as the app
// - The panel's reload remounts the frame of `PreviewBody` (works whatever the preview's origin)
// - Used by `useThreadPreview.tsx`, which also puts `PreviewBody` into the whole-window view (`PreviewAppView.tsx`)
"use client"

import { useState } from "react"
import { AppWindow, Eye, RotateCw } from "lucide-react"
import { IconButton } from "@/components/ui/IconButton"
import { PinnedPanel } from "@/features/editor/FilePanel"
import { Centered, isFramed, PreviewBody, type PreviewProps } from "./PreviewBody"

/** The file panel's pinned tab after the browser (2). */
const PREVIEW_TAB_ORDER = 3
export const PREVIEW_TAB_ID = "preview"

/** A new `pageRound` loads the frame again. */
type PanelProps = PreviewProps & { pageRound: number; isShownAsApp: boolean }

/** The panel: the preview's address and "open as app" above its body; a note instead while it is shown as the app. */
export function ThreadPreviewPanel({ preview, actions, pageRound, isShownAsApp }: PanelProps) {
  const [reloadRound, setReloadRound] = useState(0)
  if (isShownAsApp) return <Centered>The preview is open as the app</Centered>
  return (
    <div className="flex h-full flex-col">
      <div className="flex h-8 shrink-0 items-center gap-1 pl-3 pr-1 text-[10px] text-ink-faint">
        <span className="min-w-0 flex-1 truncate">{preview.url}</span>
        {isFramed(preview) && <IconButton icon={RotateCw} label="Reload the preview" onClick={() => setReloadRound((round) => round + 1)} />}
        {actions.openApp && <IconButton icon={AppWindow} label="Open as app" onClick={actions.openApp} />}
      </div>
      <PreviewBody preview={preview} actions={actions} reloadRound={reloadRound + pageRound} />
    </div>
  )
}

export function PreviewTab(props: PanelProps) {
  return (
    <PinnedPanel id={PREVIEW_TAB_ID} label="Preview" icon={Eye} order={PREVIEW_TAB_ORDER} onClose={props.actions.close} revealKey={props.actions.revealKey}>
      <ThreadPreviewPanel {...props} />
    </PinnedPanel>
  )
}
