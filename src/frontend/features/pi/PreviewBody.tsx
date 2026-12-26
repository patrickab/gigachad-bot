// The body of a thread workspace's preview (contract thread-workspaces), for the desktop's panel and whole-window view and the
// phone's full-screen view.
// - `ready` frames `url`; `starting`, `stopped` and `failed` say so; the last error (with its log tail) shows when the preview
//   failed and stays visible, folded, after an automatic restart following a crash
// - The frame's permissions are the factory task preview's (`features/factory/PreviewPane.tsx`); a tab opened from it leaves the
//   sandbox, else the browser blocks pages with a Cross-Origin-Opener-Policy there (claude.ai's sign-in)
"use client"

import type { ReactNode } from "react"
import { ErrorText } from "@/components/ui/ErrorText"
import type { WorkspacePreview } from "@/lib/domain/threads"
import type { PreviewStart } from "./useWorkspacePreview"

const FRAME_SANDBOX = "allow-scripts allow-same-origin allow-forms allow-popups allow-popups-to-escape-sandbox allow-downloads"
const START_BUTTON_CLASS = "rounded-full border border-divider bg-surface-elevated px-3 py-1.5 text-xs font-medium text-ink-muted transition-colors hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-offset-2 focus-visible:outline-ink-muted disabled:opacity-40"
const ERROR_LOG_CLASS = "max-h-64 max-w-full overflow-auto whitespace-pre-wrap break-words text-left font-mono text-[11px] text-danger scrollbar-thin"

export interface PreviewActions extends PreviewStart {
  /** Stop the preview, which closes its tab. */
  close: () => void
  /** Changes when the user opened the preview: its tab comes to the front. */
  revealKey: string | null
  /** Null when the repo does not offer the preview as the app. */
  openApp: (() => void) | null
}

export interface PreviewProps {
  preview: WorkspacePreview
  actions: PreviewActions
}

export function Centered({ children }: { children: ReactNode }) {
  return <div className="flex h-full flex-col items-center justify-center gap-3 px-6 text-center text-xs text-ink-faint">{children}</div>
}

function StartButton({ actions }: { actions: PreviewStart }) {
  return <button type="button" disabled={actions.isStarting} onClick={actions.start} className={START_BUTTON_CLASS}>Start preview</button>
}

export function isFramed(preview: WorkspacePreview): boolean {
  return preview.state !== "starting" && preview.state !== "stopped" && preview.state !== "failed" && preview.url !== null
}

/** The preview's state, or its frame once ready; a new `reloadRound` loads the frame again. */
export function PreviewBody({ preview, actions, reloadRound = 0 }: { preview: WorkspacePreview; actions: PreviewStart; reloadRound?: number }) {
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
      <iframe key={`${preview.url}#${reloadRound}`} title="Workspace preview" src={preview.url} sandbox={FRAME_SANDBOX} allow="fullscreen" className="min-h-0 w-full flex-1 border-0 bg-paper" />
    </div>
  )
}
