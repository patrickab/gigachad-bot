// The `Preview` tab of the file panel: a thread workspace's preview below a bar that reloads it, gives it fresh data, points at an element for the
// agent, or opens it as the app.
"use client"

import { useState } from "react"
import { AppWindow, DatabaseBackup, Eye, RotateCw, SquareMousePointer } from "lucide-react"
import { IconButton } from "@/components/ui/IconButton"
import { useEscapeLayer } from "@/hooks/useEscapeLayer"
import { PinnedPanel } from "@/features/editor/FilePanel"
import { Centered, isFramed, PreviewBody, useDataReplacement, type PreviewProps } from "@/features/threads/PreviewBody"
import type { PickRequest } from "@/features/threads/previewPick"

export const PREVIEW_TAB_ID = "preview"

/** A new `pageRound` loads the frame again. */
type PanelProps = PreviewProps & { pageRound: number; isShownAsApp: boolean }

export function ThreadPreviewPanel({ preview, actions, pageRound, isShownAsApp }: PanelProps) {
  const [reloadRound, setReloadRound] = useState(0)
  const [isPicking, setPicking] = useState(false)
  const [hasNoPicker, setHasNoPicker] = useState(false)
  const replacement = useDataReplacement(actions)
  // The keyboard stays in the app after the button was pressed, so the page never hears this Escape
  useEscapeLayer(() => setPicking(false), isPicking)
  if (isShownAsApp) return <Centered>The preview is open as the app</Centered>
  const togglePicking = () => {
    setHasNoPicker(false)
    setPicking(!isPicking)
  }
  const pick: PickRequest = {
    onPicked: (element) => {
      setPicking(false)
      actions.onPicked(element)
    },
    onEnded: (isUnsupported) => {
      setPicking(false)
      setHasNoPicker(isUnsupported)
    },
  }
  const status = isPicking ? "Click an element, Esc to cancel" : hasNoPicker ? "This page cannot be pointed at. Reload it and try again" : preview.url
  const isPageShown = isFramed(preview) && !actions.isReplacingData
  return (
    <div className="flex h-full flex-col">
      <div className="flex h-8 shrink-0 items-center gap-1 pl-3 pr-1 text-[10px] text-ink-faint">
        <span className="min-w-0 flex-1 truncate" role="status">{status}</span>
        {isPageShown && <IconButton icon={SquareMousePointer} label="Point at an element for the agent" className={isPicking ? "bg-hover text-ink" : undefined} onClick={togglePicking} />}
        {isPageShown && <IconButton icon={RotateCw} label="Reload the preview" onClick={() => setReloadRound((round) => round + 1)} />}
        {isPageShown && preview.copies_data && <IconButton icon={DatabaseBackup} label="Replace the data by a fresh copy" disabled={actions.isStarting} onClick={replacement.ask} />}
        {actions.openApp && <IconButton icon={AppWindow} label="Open as app" onClick={actions.openApp} />}
      </div>
      <PreviewBody preview={preview} actions={actions} reloadRound={reloadRound + pageRound} pick={isPicking ? pick : null} />
      {replacement.dialog}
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
