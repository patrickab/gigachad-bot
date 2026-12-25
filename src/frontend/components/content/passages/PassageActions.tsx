// The two buttons at a selected passage: Ask and Comment. Pressing one keeps the selection.
"use client"

import { createPortal } from "react-dom"

function Action({ name, label, onActivate }: { name: string; label: string; onActivate: () => void }) {
  return (
    <button
      type="button"
      aria-label={label}
      onPointerDown={(event) => event.preventDefault()}
      onClick={onActivate}
      className="flex h-7 items-center rounded-full px-2.5 text-xs text-ink-muted transition-colors hover:bg-hover hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted"
    >
      {name}
    </button>
  )
}

export function PassageActions({ bounds, onAsk, onComment }: { bounds: DOMRect; onAsk?: () => void; onComment?: () => void }) {
  return createPortal(
    <div
      role="toolbar"
      aria-label="Selected text"
      data-passage-ui
      style={{ left: Math.max(8, Math.min(bounds.right - 14, window.innerWidth - 140)), top: Math.min(bounds.bottom + 6, window.innerHeight - 44) }}
      className="fixed z-[85] flex gap-0.5 rounded-full border border-divider/50 bg-surface p-0.5 shadow-[var(--shadow-md)]"
    >
      {onAsk && <Action name="Ask" label="Ask about selection" onActivate={onAsk} />}
      {onComment && <Action name="Comment" label="Comment on selection" onActivate={onComment} />}
    </div>,
    document.body,
  )
}
