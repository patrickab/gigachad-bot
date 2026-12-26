"use client"

import { useEffect, useRef, type ElementType, type ReactNode, type RefObject } from "react"
import { createPortal } from "react-dom"
import { useEscapeLayer } from "@/hooks/useEscapeLayer"
import { ModalBackdrop } from "@/components/ui/ModalBackdrop"
import { motion, AnimatePresence, useReducedMotion } from "framer-motion"

const QUIET_BUTTON_CLASS = "rounded-full px-3 py-1.5 text-xs text-ink-muted transition-colors hover:bg-hover hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted"
const CONFIRM_BUTTON_CLASS = "rounded-full border border-divider bg-surface-elevated px-3 py-1.5 text-xs font-medium text-danger transition-colors focus-visible:outline focus-visible:outline-1 focus-visible:outline-offset-2 focus-visible:outline-ink-muted"
const DEFAULT_PANEL_CLASS = "rounded-2xl bg-paper shadow-[var(--shadow-xl),var(--inner-highlight)]"

interface DialogProps {
  open: boolean
  onClose: () => void
  icon: ElementType
  title: ReactNode
  /** Element focused once the enter animation has mounted it. */
  initialFocusRef?: RefObject<HTMLElement | null>
  /** Surface classes of the card; sizing is fixed by the shell. The card does not clip, so a select's list may reach past its edge. */
  panelClassName?: string
  /** Max-width class of the card, `max-w-sm` by default. */
  widthClassName?: string
  children: ReactNode
}

/** Centered modal shell: backdrop, animated card with icon + title header, Escape and backdrop-click close. The card fades and grows in, instantly under reduced motion. */
export function Dialog({ open, onClose, icon: Icon, title, initialFocusRef, panelClassName = DEFAULT_PANEL_CLASS, widthClassName = "max-w-sm", children }: DialogProps) {
  const reduceMotion = useReducedMotion()
  useEffect(() => {
    if (!open) return
    // Wait for the enter animation to mount the input before focusing
    const timer = setTimeout(() => initialFocusRef?.current?.focus(), 50)
    return () => clearTimeout(timer)
  }, [open, initialFocusRef])

  useEscapeLayer(onClose, open)

  return (
    <AnimatePresence>
      {open && (
        <ModalBackdrop onClose={onClose} className="z-[var(--z-dialog)]">
          <motion.div
            initial={{ opacity: 0, scale: 0.97, y: 4 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            exit={{ opacity: 0, scale: 0.98, y: 2, transition: { duration: reduceMotion ? 0 : 0.12, ease: "easeIn" } }}
            transition={{ duration: reduceMotion ? 0 : 0.18, ease: "easeOut" }}
            onClick={(e) => e.stopPropagation()}
            className={`w-full ${widthClassName} mx-4 ${panelClassName}`}
          >
            <div className="px-5 pt-5 pb-3">
              <div className="flex items-center gap-2 text-sm font-medium text-ink">
                <Icon className="h-4 w-4 text-ink" />
                {title}
              </div>
            </div>
            {children}
          </motion.div>
        </ModalBackdrop>
      )}
    </AnimatePresence>
  )
}

/**
 * A yes/no question in a `Dialog`: Enter confirms (unless on Cancel), Escape and the backdrop cancel.
 *
 * - In a portal: a `backdrop-filter` around the caller would hold a fixed overlay inside its box
 * - A press on it counts as inside for the menu or picker that asked, which stays open
 */
export function ConfirmDialog({ open, icon, title, body, confirmLabel, onConfirm, onCancel }: {
  open: boolean
  icon: ElementType
  title: string
  body: string
  confirmLabel: string
  onConfirm: () => void
  onCancel: () => void
}) {
  const confirmRef = useRef<HTMLButtonElement>(null)
  if (typeof document === "undefined") return null
  return createPortal(
    <div className="contents" onMouseDown={(event) => event.stopPropagation()}>
      <Dialog open={open} onClose={onCancel} icon={icon} title={title} initialFocusRef={confirmRef}>
        <div
          className="px-5 pb-5"
          onKeyDown={(event) => {
            if (event.key !== "Enter" || (event.target as HTMLElement).dataset.cancel !== undefined) return
            event.preventDefault()
            onConfirm()
          }}
        >
          <p className="break-words text-sm text-ink-muted">{body}</p>
          <div className="flex items-center justify-end gap-2 pt-4">
            <button type="button" data-cancel onClick={onCancel} className={QUIET_BUTTON_CLASS}>Cancel</button>
            <button type="button" ref={confirmRef} onClick={onConfirm} className={CONFIRM_BUTTON_CLASS}>{confirmLabel}</button>
          </div>
        </div>
      </Dialog>
    </div>,
    document.body,
  )
}
