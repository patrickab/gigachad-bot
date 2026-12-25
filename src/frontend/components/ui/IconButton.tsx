import type { PointerEvent } from "react"
import type { LucideIcon } from "lucide-react"
import { cn } from "@/lib/utils"

interface IconButtonProps {
  icon: LucideIcon
  /** Accessible name, the button has no visible text. */
  label: string
  onClick: () => void
  /** Starts a drag of the button, a plain click still runs `onClick`. */
  onPointerDown?: (event: PointerEvent<HTMLElement>) => void
  disabled?: boolean
  /** Red ink, e.g. after the button's last action failed. */
  danger?: boolean
  /** Merged over the quiet default look, e.g. another hover fill on a raised panel. */
  className?: string
}

/** Small square icon button: quiet ink, a hover fill, a keyboard focus ring and a dimmed disabled state. */
export function IconButton({ icon: Icon, label, onClick, onPointerDown, disabled, danger, className }: IconButtonProps) {
  return <button
    type="button"
    aria-label={label}
    disabled={disabled}
    onClick={onClick}
    onPointerDown={onPointerDown}
    className={cn("flex h-7 w-7 shrink-0 items-center justify-center rounded-md text-ink-subtle transition-colors hover:bg-hover hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted disabled:pointer-events-none disabled:opacity-40", danger && "text-danger hover:text-danger", className)}
  >
    <Icon className="h-3.5 w-3.5" aria-hidden="true" />
  </button>
}
