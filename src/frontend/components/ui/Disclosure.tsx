// The app's fold-out row: a chevron line that opens and closes the content below it.
// - Content mounts only while open: what it loads waits until then, and its state is lost on closing
// - Only omitted (undefined) `children` make the row static, null still gives it a toggle
"use client"

import { useId, useState, type ReactNode } from "react"
import { ChevronRight, type LucideIcon } from "lucide-react"
import { cn } from "@/lib/utils"

interface DisclosureProps {
  summary: ReactNode
  icon?: LucideIcon
  defaultOpen?: boolean
  /** Given, the owner holds the open state and follows `onOpenChange`. */
  open?: boolean
  onOpenChange?: (open: boolean) => void
  summaryClassName?: string
  /** Controls at the row's right, outside its toggle, shown on hover or focus. */
  actions?: ReactNode
  /** Shown below the row whether open or not, above the content. */
  between?: ReactNode
  /** Rendered below the row while open. Omitted, the row is static: no button, a blank where the chevron sits. */
  children?: ReactNode
  /** Without `children`: the row is a button that calls it, e.g. to open a detail elsewhere. */
  onSelect?: () => void
  className?: string
  contentClassName?: string
}

const ROW = "flex h-7 w-full min-w-0 items-center gap-2 rounded text-left text-xs text-ink-muted"
const ROW_BUTTON = "hover:text-ink"

// The actions' space is kept while they are hidden, so nothing shifts when they show
function WithActions({ row, actions }: { row: ReactNode; actions?: ReactNode }) {
  if (actions === undefined || actions === null || actions === false) return row
  return (
    <div className="group/row flex min-w-0 items-center gap-1">
      {row}
      <div className="flex shrink-0 items-center opacity-0 transition-opacity focus-within:opacity-100 group-hover/row:opacity-100">{actions}</div>
    </div>
  )
}

export function Disclosure({ summary, icon: Icon, actions, defaultOpen = false, open: openByOwner, onOpenChange, summaryClassName, between, children, onSelect, className, contentClassName }: DisclosureProps) {
  const [ownOpen, setOwnOpen] = useState(defaultOpen)
  const open = openByOwner ?? ownOpen
  const contentId = useId()
  const toggle = () => {
    setOwnOpen(!open)
    onOpenChange?.(!open)
  }
  const icon = Icon && <Icon aria-hidden className="h-3 w-3 shrink-0 self-center" />
  if (children === undefined) {
    const rowContent = <><span aria-hidden className="w-3 shrink-0" />{icon}{summary}</>
    const row = onSelect
      ? <button type="button" onClick={onSelect} className={cn(ROW, ROW_BUTTON, summaryClassName)}>{rowContent}</button>
      : <div className={cn(ROW, summaryClassName)}>{rowContent}</div>
    return (
      <div className={className}>
        <WithActions actions={actions} row={row} />
        {between}
      </div>
    )
  }
  return (
    <div className={className}>
      <WithActions actions={actions} row={
        <button
          type="button"
          aria-expanded={open}
          aria-controls={open ? contentId : undefined}
          onClick={toggle}
          className={cn(ROW, ROW_BUTTON, summaryClassName)}
        >
          <ChevronRight aria-hidden className={cn("h-3 w-3 shrink-0 self-center text-ink-faint transition-transform", open && "rotate-90")} />
          {icon}
          {summary}
        </button>
      } />
      {between}
      {open && <div id={contentId} className={contentClassName}>{children}</div>}
    </div>
  )
}
