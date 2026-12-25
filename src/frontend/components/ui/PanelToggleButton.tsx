import { PanelLeft, PanelLeftClose, PanelRight, PanelRightClose, type LucideIcon } from "lucide-react"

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

const TOP_BAR_BUTTON = "flex size-8.5 items-center justify-center rounded-full text-ink-muted hover:text-ink hover:bg-hover transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-divider-strong disabled:opacity-40 disabled:pointer-events-none"

/** Opens a side panel from a pill of the top bar. */
export function TopBarPanelButton({ icon: Icon, label, onClick }: { icon: LucideIcon; label: string; onClick: () => void }) {
  return (
    <button type="button" aria-label={label} onClick={onClick} className={TOP_BAR_BUTTON}>
      <Icon aria-hidden className="h-4 w-4" />
    </button>
  )
}
