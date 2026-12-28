// One entry of a sidebar list on a line: state dot, title, details, and icon buttons that take the details' place on hover or focus.
// Also the card that has such a line as its head, for an entry with more to show below it.
"use client"

import type { ReactNode } from "react"
import type { LucideIcon } from "lucide-react"
import { cn } from "@/lib/utils"

export const entryTitleClass = (isShown: boolean) => isShown ? "text-ink" : "text-ink-muted"

export interface RowAction {
  icon: LucideIcon
  /** Accessible name. */
  label: string
  onClick: () => void
  isDisabled?: boolean
}

export interface ListRowProps {
  title: ReactNode
  /** The state dot. null keeps its column free, so titles line up; left out, there is no column. */
  mark?: ReactNode
  /** Quiet details at the end, cut before the title is. */
  meta?: ReactNode
  /** The last column, right-aligned and never cut. */
  end?: ReactNode
  /** A quiet second line. */
  note?: ReactNode
  actions?: readonly RowAction[]
  /** Accessible name, by default all the row says. */
  label?: string
  /** Shown on hover. */
  hint?: string
  /** Whether what it opens is on screen beside the list. */
  isShown?: boolean
  isMuted?: boolean
  /** Absent for a line that opens nothing. */
  onOpen?: () => void
  className?: string
}

const LINE_CLASS = "flex h-7 min-w-0 items-center gap-2"
/** Hidden by width, so that they stay reachable by keyboard. */
const ACTIONS_CLASS = "flex h-7 w-0 shrink-0 items-center overflow-hidden opacity-0 group-hover/line:w-auto group-hover/line:opacity-100 group-has-[:focus-visible]/line:w-auto group-has-[:focus-visible]/line:opacity-100 [@media(hover:none)]:w-auto [@media(hover:none)]:opacity-100"

export function ListRow({ title, mark, meta, end, note, actions = [], label, hint, isShown = false, isMuted = false, onOpen, className }: ListRowProps) {
  const detailsClass = cn("shrink-0 text-[10px] text-ink-subtle", actions.length > 0 && "[@media(hover:hover)]:group-hover/line:hidden [@media(hover:hover)]:group-has-[:focus-visible]/line:hidden")
  const line = <><span className={LINE_CLASS}>
    {mark !== undefined && <span className="flex w-3 shrink-0 justify-center">{mark}</span>}
    <span className={cn("min-w-0 flex-1 truncate", mark !== undefined && "pl-1")}>{title}</span>
    {meta && <span className={cn("max-w-28 truncate", detailsClass)}>{meta}</span>}
    {end !== undefined && <span className={cn("min-w-6 text-right tabular-nums", detailsClass)}>{end}</span>}
  </span>
  {note && <span className={cn("block truncate pb-1.5 text-ink-subtle", mark !== undefined && "pl-6")}>{note}</span>}
  </>
  return (
    <div className={cn("group/line flex min-w-0 items-start rounded-md px-2 text-xs transition-colors", entryTitleClass(isShown), isMuted && !isShown && "text-ink-faint",
      onOpen && "hover:bg-surface-elevated hover:text-ink has-[:focus-visible]:bg-surface-elevated", className)}>
      {onOpen
        ? <button type="button" aria-label={label} aria-current={isShown || undefined} title={hint} onClick={onOpen} className="min-w-0 flex-1 rounded-md text-left">{line}</button>
        : <div title={hint} className="min-w-0 flex-1">{line}</div>}
      {actions.length > 0 && <span className={ACTIONS_CLASS}>
        {actions.map(({ icon: Icon, label: name, onClick, isDisabled }) => (
          <button key={name} type="button" aria-label={name} title={name} disabled={isDisabled} onClick={onClick}
            className="rounded p-1 text-ink-faint transition-colors hover:text-ink disabled:pointer-events-none disabled:opacity-40">
            <Icon aria-hidden className="h-3 w-3" />
          </button>
        ))}
      </span>}
    </div>
  )
}

/** The card around a `StatusCardHead` and what belongs below it. */
export function StatusCard({ name, children }: { name: string; children: ReactNode }) {
  return <div role="group" aria-label={name} className="flex min-w-0 flex-col gap-0.5 rounded-lg bg-surface-elevated px-3 py-1.5 text-[11px] text-ink-muted">{children}</div>
}

/** The line at the top of a `StatusCard`. */
export function StatusCardHead(row: Omit<ListRowProps, "className">) {
  return <ListRow {...row} className="px-0 font-medium hover:bg-transparent has-[:focus-visible]:bg-hover" />
}
