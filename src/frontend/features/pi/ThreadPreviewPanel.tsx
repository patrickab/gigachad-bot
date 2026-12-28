// The `Preview` tab of the file panel: a thread workspace's preview below a bar that reloads it or opens it as the app.
"use client"

import { useState } from "react"
import { AppWindow, Eye, RotateCw } from "lucide-react"
import { IconButton } from "@/components/ui/IconButton"
import { PinnedPanel } from "@/features/editor/FilePanel"
import { Centered, isFramed, PreviewBody, type PreviewProps } from "./PreviewBody"

export const PREVIEW_TAB_ID = "preview"

/** A new `pageRound` loads the frame again. */
type PanelProps = PreviewProps & { pageRound: number; isShownAsApp: boolean }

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
    <PinnedPanel id={PREVIEW_TAB_ID} label="Preview" icon={Eye} place="preview" onClose={props.actions.close} revealKey={props.actions.revealKey}>
      <ThreadPreviewPanel {...props} />
    </PinnedPanel>
  )
}
