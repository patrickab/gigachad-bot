// Small square button that shows only an icon.
import type { PointerEvent } from "react"
import type { LucideIcon } from "lucide-react"
import { cn } from "@/lib/utils"

interface IconButtonProps {
  icon: LucideIcon
  /** Accessible name. */
  label: string
  onClick: () => void
  /** Starts a drag of the button, a plain click still runs `onClick`. */
  onPointerDown?: (event: PointerEvent<HTMLElement>) => void
  disabled?: boolean
  danger?: boolean
  /** Whether what the button switches is on. */
  isPressed?: boolean
  /** Wins over the default look. */
  className?: string
}

export function IconButton({ icon: Icon, label, onClick, onPointerDown, disabled, danger, isPressed, className }: IconButtonProps) {
  return <button
    type="button"
    aria-label={label}
    aria-pressed={isPressed}
    disabled={disabled}
    onClick={onClick}
    onPointerDown={onPointerDown}
    className={cn("flex h-7 w-7 shrink-0 items-center justify-center rounded-md text-ink-subtle transition-colors hover:bg-hover hover:text-ink disabled:pointer-events-none disabled:opacity-40", danger && "text-danger hover:text-danger", className)}
  >
    <Icon className="h-3.5 w-3.5" aria-hidden="true" />
  </button>
}
