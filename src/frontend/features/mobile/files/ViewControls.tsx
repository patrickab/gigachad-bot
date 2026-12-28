// Floating touch controls of the phone's file views, such as zoom, in the view's bottom-right corner.
"use client"

import type { ReactNode } from "react"

export function ViewControls({ children }: { children: ReactNode }) {
  return (
    <div className="absolute right-3 bottom-3 z-10 flex items-center rounded-lg border border-divider/60 bg-surface-elevated/90 shadow-[var(--shadow-md)] backdrop-blur-sm">
      {children}
    </div>
  )
}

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
