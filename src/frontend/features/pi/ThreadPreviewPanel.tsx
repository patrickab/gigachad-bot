// A thread workspace's live preview as the `Preview` pinned tab of the tab's file panel (`PinnedPanel`, a portal),
// contract thread-workspaces.
// - Pure view: the preview comes from the thread's shared workspace state, `actions` start it again and open it as the app
// - `ready` frames `url`; the panel's reload remounts the frame (works whatever the preview's origin); `starting`, `stopped` and `failed` say so; the last error (with its log tail) shows when the preview
//   failed and stays visible, folded, after an automatic restart following a crash
// - The frame's permissions are the factory task preview's (`features/factory/PreviewPane.tsx`)
// - Used by `useThreadPreview.tsx`, which also puts `PreviewBody` into the whole-window view (`PreviewAppView.tsx`)
"use client"

import { useState, type ReactNode } from "react"
import { AppWindow, MonitorPlay, RotateCw } from "lucide-react"
import { ErrorText } from "@/components/ui/ErrorText"
import { IconButton } from "@/components/ui/IconButton"
import { PinnedPanel } from "@/features/editor/FilePanel"
import type { WorkspacePreview } from "@/lib/domain/threads"

/** The file panel's pinned tab after the browser (2). */
const PREVIEW_TAB_ORDER = 3

const FRAME_SANDBOX = "allow-scripts allow-same-origin allow-forms allow-popups allow-downloads"
const START_BUTTON_CLASS = "rounded-full border border-divider bg-surface-elevated px-3 py-1.5 text-xs font-medium text-ink-muted transition-colors hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-offset-2 focus-visible:outline-ink-muted disabled:opacity-40"
const ERROR_LOG_CLASS = "max-h-64 max-w-full overflow-auto whitespace-pre-wrap break-words text-left font-mono text-[11px] text-danger scrollbar-thin"

export interface PreviewActions {
  /** Select the preview again, which starts it unless it runs. */
  start: () => void
  isStarting: boolean
  /** The last failed start, "" when none. */
  error: string
  /** Stop the preview, which closes its tab. */
  close: () => void
  /** Changes when the user opened the preview: its tab comes to the front. */
  revealKey: string | null
  /** Null when the repo does not offer the preview as the app. */
  openApp: (() => void) | null
}

interface PreviewProps {
  preview: WorkspacePreview
  actions: PreviewActions
}

function Centered({ children }: { children: ReactNode }) {
  return <div className="flex h-full flex-col items-center justify-center gap-3 px-6 text-center text-xs text-ink-faint">{children}</div>
}

function StartButton({ actions }: { actions: PreviewActions }) {
  return <button type="button" disabled={actions.isStarting} onClick={actions.start} className={START_BUTTON_CLASS}>Start preview</button>
}

function isFramed(preview: WorkspacePreview): boolean {
  return preview.state !== "starting" && preview.state !== "stopped" && preview.state !== "failed" && preview.url !== null
}

/** The preview's state, or its frame once ready; a new `reloadRound` loads the frame again. */
export function PreviewBody({ preview, actions, reloadRound = 0 }: PreviewProps & { reloadRound?: number }) {
  if (preview.state === "starting") {
    return (
      <Centered>
        <span role="status">Starting the preview</span>
        {preview.error && <pre aria-label="Preview error" className={ERROR_LOG_CLASS}>{preview.error}</pre>}
        <ErrorText>{actions.error}</ErrorText>
      </Centered>
    )
  }
  if (preview.state === "stopped") {
    return (
      <Centered>
        <span role="status">The preview is stopped</span>
        <StartButton actions={actions} />
        <ErrorText>{actions.error}</ErrorText>
      </Centered>
    )
  }
  if (preview.state === "failed" || preview.url === null) {
    return (
      <Centered>
        <span role="status">The preview failed</span>
        <pre aria-label="Preview error" className={ERROR_LOG_CLASS}>{preview.error ?? "The preview failed to start"}</pre>
        <StartButton actions={actions} />
        <ErrorText>{actions.error}</ErrorText>
      </Centered>
    )
  }
  return (
    <div className="flex min-h-0 flex-1 flex-col">
      {preview.error && (
        <details className="shrink-0 px-3 py-1 text-[11px] text-ink-faint">
          <summary className="cursor-pointer">Restarted after a crash</summary>
          <pre aria-label="Preview error" className={ERROR_LOG_CLASS}>{preview.error}</pre>
        </details>
      )}
      <iframe key={`${preview.url}#${reloadRound}`} title="Workspace preview" src={preview.url} sandbox={FRAME_SANDBOX} className="min-h-0 w-full flex-1 border-0 bg-paper" />
    </div>
  )
}

/** The panel: the preview's address and "open as app" above its body; a note instead while it is shown as the app. */
export function ThreadPreviewPanel({ preview, actions, isShownAsApp }: PreviewProps & { isShownAsApp: boolean }) {
  const [reloadRound, setReloadRound] = useState(0)
  if (isShownAsApp) return <Centered>The preview is open as the app</Centered>
  return (
    <div className="flex h-full flex-col">
      <div className="flex h-8 shrink-0 items-center gap-1 pl-3 pr-1 text-[10px] text-ink-faint">
        <span className="min-w-0 flex-1 truncate">{preview.url}</span>
        {isFramed(preview) && <IconButton icon={RotateCw} label="Reload the preview" onClick={() => setReloadRound((round) => round + 1)} />}
        {actions.openApp && <IconButton icon={AppWindow} label="Open as app" onClick={actions.openApp} />}
      </div>
      <PreviewBody preview={preview} actions={actions} reloadRound={reloadRound} />
    </div>
  )
}

export function PreviewTab(props: PreviewProps & { isShownAsApp: boolean }) {
  return (
    <PinnedPanel id="preview" label="Preview" icon={MonitorPlay} order={PREVIEW_TAB_ORDER} onClose={props.actions.close} revealKey={props.actions.revealKey}>
      <ThreadPreviewPanel {...props} />
    </PinnedPanel>
  )
}
