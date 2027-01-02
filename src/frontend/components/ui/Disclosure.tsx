// The app's fold-out row, and a static row that lines up with it.
"use client"

import { useId, useState, type ReactNode } from "react"
import { ChevronRight, type LucideIcon } from "lucide-react"
import { cn } from "@/lib/utils"

interface StaticRowProps {
  /** The row's text, also the accessible name of a fold-out row. */
  summary: ReactNode
  icon?: LucideIcon
  /** Classes of the line that holds icon and summary. */
  summaryClassName?: string
  /** Controls at the row's right, shown on hover or focus. */
  actions?: ReactNode
  /** Always shown below the row, above the content of a fold-out one. */
  between?: ReactNode
  className?: string
}

interface DisclosureProps extends StaticRowProps {
  defaultOpen?: boolean
  /** Given, the owner holds the open state and follows `onOpenChange`. */
  open?: boolean
  onOpenChange?: (open: boolean) => void
  children: ReactNode
  contentClassName?: string
}

const ROW = "flex h-7 w-full min-w-0 items-center gap-2 rounded text-left text-xs text-ink-muted"

function WithActions({ row, actions }: { row: ReactNode; actions?: ReactNode }) {
  if (actions === undefined || actions === null || actions === false) return row
  return (
    <div className="group/row flex min-w-0 items-center gap-1">
      {row}
      <div className="flex shrink-0 items-center hidden-until-hover transition-opacity focus-within:opacity-100 group-hover/row:opacity-100">{actions}</div>
    </div>
  )
}

function RowIcon({ icon: Icon }: { icon?: LucideIcon }) {
  return Icon && <Icon aria-hidden className="h-3 w-3 shrink-0 self-center" />
}

/** A row with nothing to open: a blank where a fold-out row has its chevron. */
export function StaticRow({ summary, icon, actions, summaryClassName, between, className }: StaticRowProps) {
  return (
    <div className={className}>
      <WithActions actions={actions} row={
        <div className={cn(ROW, summaryClassName)}>
          <span aria-hidden className="w-3 shrink-0" />
          <RowIcon icon={icon} />
          {summary}
        </div>
      } />
      {between}
    </div>
  )
}

/** A row that opens and closes the content below it. The content is mounted only while open, so closing loses its state. */
export function Disclosure({ summary, icon, actions, defaultOpen = false, open: openByOwner, onOpenChange, summaryClassName, between, children, className, contentClassName }: DisclosureProps) {
  const [ownOpen, setOwnOpen] = useState(defaultOpen)
  const open = openByOwner ?? ownOpen
  const contentId = useId()
  const toggle = () => {
    setOwnOpen(!open)
    onOpenChange?.(!open)
  }
  return (
    <div className={className}>
      <WithActions actions={actions} row={
        <button
          type="button"
          aria-expanded={open}
          aria-controls={open ? contentId : undefined}
          onClick={toggle}
          className={cn(ROW, "hover:text-ink", summaryClassName)}
        >
          <ChevronRight aria-hidden className={cn("h-3 w-3 shrink-0 self-center text-ink-faint transition-transform", open && "rotate-90")} />
          <RowIcon icon={icon} />
          {summary}
        </button>
      } />
      {between}
      {open && <div id={contentId} className={contentClassName}>{children}</div>}
    </div>
  )
}
