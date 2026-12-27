"use client"

import type { LucideIcon } from "lucide-react"
import { createPortal } from "react-dom"
import { FloatingWindow } from "@/components/ui/FloatingWindow"

const QUIET_BUTTON_CLASS = "rounded-full px-3 py-1.5 text-xs text-ink-muted transition-colors hover:bg-hover hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted"
const CONFIRM_BUTTON_CLASS = "rounded-full border border-divider bg-surface-elevated px-3 py-1.5 text-xs font-medium text-danger transition-colors focus-visible:outline focus-visible:outline-1 focus-visible:outline-offset-2 focus-visible:outline-ink-muted"

/**
 * A yes/no question in a dialog window: Enter confirms (unless on Cancel), Escape and the backdrop cancel.
 *
 * - A press on it counts as inside for the menu or picker that asked, which stays open
 */
export function ConfirmDialog({ open, icon, title, body, confirmLabel, onConfirm, onCancel }: {
  open: boolean
  icon: LucideIcon
  title: string
  body: string
  confirmLabel: string
  onConfirm: () => void
  onCancel: () => void
}) {
  if (typeof document === "undefined") return null
  // The wrapper lies in the body too, so it puts no element among the caller's
  return createPortal(
    <div className="contents" onMouseDown={(event) => event.stopPropagation()}>
      <FloatingWindow open={open} variant="dialog" onClose={onCancel} icon={icon} title={title}>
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
