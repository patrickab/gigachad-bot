// Floating touch controls of the phone's file views (zoom, fit): a bar in the view's bottom-right corner, above the safe area.
// - The zoomable views pair them with pinch gestures, so nothing depends on hover, a wheel or a keyboard
// - Each button is 44 px square, the phone UI's minimum touch target
"use client"

import type { ReactNode } from "react"

/** The bar holding a view's control buttons. */
export function ViewControls({ children }: { children: ReactNode }) {
  return (
    <div className="absolute right-3 bottom-3 z-10 flex items-center rounded-lg border border-divider/60 bg-surface-elevated/90 shadow-[var(--shadow-md)] backdrop-blur-sm">
      {children}
    </div>
  )
}

/** One icon button of the bar; `label` names it for assistive technology. */
export function ViewControlButton({ label, onClick, disabled = false, children }: {
  label: string
  onClick: () => void
  disabled?: boolean
  children: ReactNode
}) {
  return (
    <button
      type="button"
      aria-label={label}
      onClick={onClick}
      disabled={disabled}
      className="flex h-11 w-11 items-center justify-center rounded-lg text-ink-subtle active:bg-hover disabled:text-ink-faint"
    >
      {children}
    </button>
  )
}
