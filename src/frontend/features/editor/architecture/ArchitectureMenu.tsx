// The text button of the controls around the architecture diagram.
"use client"

import type { ButtonHTMLAttributes } from "react"
import type { LucideIcon } from "lucide-react"
import { cn } from "@/lib/utils"

/** A button with a visible label; `iconOnly` keeps the label for assistive tech alone. */
export function ArchitectureButton({ icon: Icon, label, iconOnly = false, raised = false, className, ...props }: Omit<ButtonHTMLAttributes<HTMLButtonElement>, "type" | "children"> & {
  icon?: LucideIcon
  label: string
  iconOnly?: boolean
  /** Bordered, for a button that stands alone. */
  raised?: boolean
}) {
  return (
    <button {...props} type="button"
      className={cn("flex min-h-7 shrink-0 items-center justify-center gap-1.5 rounded-full px-2 text-xs text-ink-subtle transition-colors hover:bg-hover hover:text-ink aria-expanded:bg-hover aria-expanded:text-ink aria-pressed:bg-hover aria-pressed:text-ink pointer-coarse:min-h-11 pointer-coarse:min-w-11",
        raised && "border border-divider bg-surface-elevated px-3 font-medium text-ink-muted", className)}>
      {Icon && <Icon aria-hidden className="h-3.5 w-3.5" />}
      <span className={cn(iconOnly && "sr-only")}>{label}</span>
    </button>
  )
}
