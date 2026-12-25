import { PanelLeft, PanelLeftClose, PanelRight, PanelRightClose, type LucideIcon } from "lucide-react"
import { cn } from "@/lib/utils"
import { StatusDot } from "./StatusDot"

const ICONS = {
  left: { open: PanelLeftClose, closed: PanelLeft },
  right: { open: PanelRightClose, closed: PanelRight },
}

/** Icon button toggling the panel on `side`: its close icon while `open`, its open icon otherwise. */
export function PanelToggleButton({ open, onClick, openLabel, closeLabel, side = "right" }: {
  open: boolean
  onClick: () => void
  openLabel: string
  closeLabel: string
  side?: "left" | "right"
}) {
  const Icon = open ? ICONS[side].open : ICONS[side].closed
  return (
    <button
      aria-label={open ? closeLabel : openLabel}
      onClick={() => onClick()}
      className="flex h-7 w-7 shrink-0 items-center justify-center rounded-md text-ink-subtle hover:text-ink hover:bg-hover transition-colors"
    >
      <Icon className="h-4 w-4" />
    </button>
  )
}

const TOP_BAR_BUTTON = "relative flex size-8.5 items-center justify-center rounded-full text-ink-muted hover:text-ink hover:bg-hover transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-divider-strong disabled:opacity-40 disabled:pointer-events-none"

/** Shows one panel from a pill of a bar: `isShown` marks the panel in view, `isActive` puts a dot on one something works in. */
export function TopBarPanelButton({ icon: Icon, label, isShown, isActive = false, onClick }: { icon: LucideIcon; label: string; isShown: boolean; isActive?: boolean; onClick: () => void }) {
  return (
    <button type="button" aria-label={label} aria-pressed={isShown} onClick={onClick} className={cn(TOP_BAR_BUTTON, isShown && "bg-hover text-ink")}>
      <Icon aria-hidden className="h-4 w-4" />
      {isActive && <StatusDot tone="active" className="absolute right-1.5 top-1.5" />}
    </button>
  )
}
