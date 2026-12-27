// One entry of a list in a sidebar on a single line, with an optional second one, and the card that carries such a line as its head.
// - `ListRow`: state dot, title, details, and icon buttons that take the details' place on hover or focus
// - `StatusCard`: a card whose head is such a line (`StatusCardHead`), for an entry with more to show below it, e.g. a plan with its tree
// - What is open beside the list has the brighter title, the others are muted: a selection never changes the background
// - Holds no data: the caller says what a press and each action do
"use client"

import type { ReactNode } from "react"
import type { LucideIcon } from "lucide-react"
import { cn } from "@/lib/utils"

/** The title of an entry in a sidebar: bright for the one that is open. */
export const entryTitleClass = (isShown: boolean) => isShown ? "text-ink" : "text-ink-muted"

export interface RowAction {
  icon: LucideIcon
  /** Accessible name, the button has no visible text. */
  label: string
  onClick: () => void
  isDisabled?: boolean
}

export interface ListRowProps {
  title: ReactNode
  /** The state dot (`StatusDot`). null keeps its column free, so titles line up; left out, there is no column. */
  mark?: ReactNode
  /** Quiet details at the end, cut before the title is. */
  meta?: ReactNode
  /** The last column, right-aligned and never cut: an age or a count. */
  end?: ReactNode
  /** A quiet second line, e.g. what the entry needs from the user. */
  note?: ReactNode
  actions?: readonly RowAction[]
  /** Accessible name, by default all the row says. */
  label?: string
  /** Shown on hover, e.g. a title that may be cut or a description. */
  hint?: string
  /** What it opens is on screen beside the list. */
  isShown?: boolean
  /** Fainter than the others, e.g. paused. */
  isMuted?: boolean
  /** Absent for a line that opens nothing. */
  onOpen?: () => void
  className?: string
}

const LINE_CLASS = "flex h-7 min-w-0 items-center gap-2"
/** Without width until shown, so that they stay reachable by keyboard. Without a mouse they always show, beside the details. */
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

/** The card around a `StatusCardHead` and what belongs below it; `name` is its accessible name. */
export function StatusCard({ name, children }: { name: string; children: ReactNode }) {
  return <div role="group" aria-label={name} className="flex min-w-0 flex-col gap-0.5 rounded-lg bg-surface-elevated px-3 py-1.5 text-[11px] text-ink-muted">{children}</div>
}

/** The line at the top of a `StatusCard`. A child of its own, since a tree draws it as its root row. */
export function StatusCardHead(row: Omit<ListRowProps, "className">) {
  return <ListRow {...row} className="px-0 font-medium hover:bg-transparent has-[:focus-visible]:bg-hover" />
}
