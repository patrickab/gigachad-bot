// A yes/no question in a dialog window: Enter confirms (unless on Cancel), Escape and the backdrop cancel.
"use client"

import type { LucideIcon } from "lucide-react"
import { createPortal } from "react-dom"
import { QUIET_BUTTON_CLASS } from "@/components/ui/controlClasses"
import { FloatingWindow } from "@/components/ui/FloatingWindow"
import { useIsHydrated } from "@/hooks/useIsHydrated"

const CONFIRM_BUTTON_CLASS = "rounded-full border border-divider bg-surface-elevated px-3 py-1.5 text-xs font-medium text-danger transition-colors focus-visible:outline-offset-2"

export function ConfirmDialog({ open, icon, title, body, confirmLabel, topLayer, onConfirm, onCancel }: {
  open: boolean
  icon: LucideIcon
  title: string
  body: string
  confirmLabel: string
  /** Lies above every z-index, for a question asked from a view that covers the app. */
  topLayer?: boolean
  onConfirm: () => void
  onCancel: () => void
}) {
  const isHydrated = useIsHydrated()
  if (!isHydrated) return null
  // The wrapper keeps presses from the menu or picker that asked, which would close on one outside
  return createPortal(
    <div className="contents" onMouseDown={(event) => event.stopPropagation()}>
      <FloatingWindow open={open} variant="dialog" topLayer={topLayer} onClose={onCancel} icon={icon} title={title}>
        <div
          onKeyDown={(event) => {
            if (event.key !== "Enter" || (event.target as HTMLElement).dataset.cancel !== undefined) return
            event.preventDefault()
            onConfirm()
          }}
        >
          <p className="break-words text-sm text-ink-muted">{body}</p>
          <div className="flex items-center justify-end gap-2 pt-4">
            <button type="button" data-cancel onClick={onCancel} className={QUIET_BUTTON_CLASS}>Cancel</button>
            <button type="button" autoFocus onClick={onConfirm} className={CONFIRM_BUTTON_CLASS}>{confirmLabel}</button>
          </div>
        </div>
      </FloatingWindow>
    </div>,
    document.body,
  )
}
