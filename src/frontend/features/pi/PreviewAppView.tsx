// A thread workspace's preview opened as the app (contract thread-workspaces): the preview fills the whole window above
// gigachad, with a slim bar whose control returns to it.
// - A portal into `document.body` over everything else: the window is never navigated, so gigachad keeps its state below,
//   and it works the same in the browser and the desktop app
// - `children` is the preview's body (`ThreadPreviewPanel.tsx`'s `PreviewBody`), so a restart or crash shows here as in the panel
// - Used by `useThreadPreview.tsx`, which shows it only while the thread's tab is in front
"use client"

import type { ReactNode } from "react"
import { createPortal } from "react-dom"
import { ArrowLeft } from "lucide-react"

/** Above every overlay of the app (its highest is z-[200]). */
const APP_VIEW_LAYER_CLASS = "z-[300]"

export function PreviewAppView({ url, onReturn, children }: { url: string | null; onReturn: () => void; children: ReactNode }) {
  return createPortal(
    <div role="dialog" aria-modal="true" aria-label="Preview as app" className={`fixed inset-0 ${APP_VIEW_LAYER_CLASS} flex flex-col bg-paper`}>
      <div className="flex h-7 shrink-0 items-center gap-2 border-b border-divider px-2 text-[10px] text-ink-faint">
        <button
          type="button"
          onClick={onReturn}
          className="flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] text-ink-muted transition-colors hover:bg-hover hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted"
        >
          <ArrowLeft className="h-3 w-3" aria-hidden="true" />
          Back to gigachad
        </button>
        <span className="min-w-0 flex-1 truncate">{url}</span>
      </div>
      {children}
    </div>,
    document.body,
  )
}
