// The look of a library: a searchable list of entries in sections, and the page of one. Memory, zettelkasten, scheduled tasks and findings are made of it.
// - Drawn for the left sidebar first; in a window, a wider container (`LIBRARY_CLASS`), the cards form columns
// - Holds no data and no state but which sections are open: the caller filters, opens and changes
"use client"

import type { ReactNode } from "react"
import { Disclosure } from "@/components/ui/Disclosure"
import { entryTitleClass } from "@/components/ui/ListRow"
import { SidePanelScroll } from "@/components/ui/SidePanel"
import { cn } from "@/lib/utils"

/** The box around a library: the container its parts measure themselves by, on the sidebar's surface also in a window, whose own has the color of a card. */
export const LIBRARY_CLASS = "@container flex min-h-0 flex-1 bg-surface text-ink"
/** The surface of a card, for one that is no `LibraryCard`, e.g. a text edited in place. */
export const LIBRARY_CARD_CLASS = "rounded-lg bg-surface-elevated"
/** Icon buttons on a card or a section's row. */
export const LIBRARY_ICON_CLASS = "h-6 w-6"

const QUIET_CLASS = "opacity-0 transition-opacity focus-within:opacity-100 group-hover/card:opacity-100 has-[[aria-expanded=true]]:opacity-100 [@media(hover:none)]:opacity-100"

/** Takes no space until its card is hovered or in use, but stays reachable by keyboard. */
const NO_WIDTH_CLASS = "w-0 overflow-hidden group-hover/card:w-auto group-has-[:focus-visible]/card:w-auto group-has-[[aria-expanded=true]]/card:w-auto [@media(hover:none)]:w-auto group-hover/card:overflow-visible group-has-[:focus-visible]/card:overflow-visible group-has-[[aria-expanded=true]]/card:overflow-visible [@media(hover:none)]:overflow-visible"

/** The search line with the library's `actions` at its right. */
export function LibrarySearch({ label, query, onQuery, actions }: { label: string; query: string; onQuery: (query: string) => void; actions?: ReactNode }) {
  return (
    <div className="flex h-9 shrink-0 items-center gap-0.5 pl-4 pr-2">
      <input type="search" aria-label={label} placeholder="Search" value={query} onChange={(event) => onQuery(event.target.value)}
        className="min-w-0 flex-1 bg-transparent text-xs text-ink outline-none placeholder:text-ink-faint [&::-webkit-search-cancel-button]:grayscale" />
      {actions}
    </div>
  )
}

/** The scrolling part below the search or a page's head. */
export function LibraryScroll({ children }: { children: ReactNode }) {
  return <SidePanelScroll className="px-2 pb-6 pt-2">{children}</SidePanelScroll>
}

/** A quiet line in place of cards, e.g. "No matches". */
export function LibraryNote({ children }: { children: ReactNode }) {
  return <p className="px-2 py-1.5 text-xs text-ink-faint">{children}</p>
}

/** Cards under a name that folds them away. */
export function LibrarySection({ name, count, actions, defaultOpen = true, onOpenChange, children }: {
  name: string
  count: number
  actions?: ReactNode
  defaultOpen?: boolean
  onOpenChange?: (isOpen: boolean) => void
  children: ReactNode
}) {
  return (
    <section aria-label={name}>
      <Disclosure defaultOpen={defaultOpen} onOpenChange={onOpenChange} summaryClassName="px-2 text-ink-subtle" actions={actions}
        summary={<><span className="truncate font-medium">{name}</span><span className="text-ink-faint">{count}</span></>}>
        {children}
      </Disclosure>
    </section>
  )
}

/** The cards of a section, each in an `<li>`: one below the other in the sidebar, in columns in a wide window. Only space parts them. */
export function LibraryCards({ label, children }: { label?: string; children: ReactNode }) {
  return <ul aria-label={label} className="grid grid-cols-[minmax(0,1fr)] gap-y-4 pb-5 pt-1 @2xl:grid-cols-2 @2xl:gap-x-8 @2xl:gap-y-5 @2xl:pt-2 @5xl:grid-cols-3">{children}</ul>
}

/**
 * An entry that opens something as a whole: title, summary and a quiet last line. In a list it has no box, on its own it is a card.
 *
 * - `control` always shows at its top right: a state or a switch
 * - `actions` show on hover or focus: in the line of `footer`, which has their space until then, or without one beside the title, where it is kept
 */
export function LibraryCard({ title, summary, label, control, footer, footerEnd, actions, isMuted = false, isShown, onOpen }: {
  title: string
  summary?: ReactNode
  /** Accessible name, by default the title with the summary. */
  label?: string
  control?: ReactNode
  footer?: ReactNode
  /** At the right of `footer`; gives way to `actions` while they show. */
  footerEnd?: ReactNode
  actions?: ReactNode
  isMuted?: boolean
  /** What it opens is on screen beside the library: its title is brighter than the others. Left out for a card on its own, which is always bright and has a box. */
  isShown?: boolean
  onOpen: () => void
}) {
  const hasFooter = Boolean(footer || footerEnd)
  const quiet = actions && <div className={cn("peer relative z-10 flex shrink-0 items-center has-[[aria-expanded=true]]:z-30", QUIET_CLASS, hasFooter ? cn("-my-1 -mr-1.5", NO_WIDTH_CLASS) : "-my-0.5 -mr-1.5")}>{actions}</div>
  return (
    <div className={cn("group/card relative flex h-full min-w-0 flex-col px-2 py-2 transition-colors", isShown === undefined ? cn(LIBRARY_CARD_CLASS, "px-3 hover:bg-hover") : "rounded-lg hover:bg-surface-elevated")}>
      <div className="flex min-w-0 items-start gap-2">
        {/* Its `after` spans the card, so a press anywhere on it opens */}
        <button type="button" aria-label={label} aria-current={isShown || undefined} onClick={onOpen} className="min-w-0 flex-1 text-left after:absolute after:inset-0 after:rounded-lg">
          <span className={cn("block text-pretty text-sm font-medium leading-[1.3] transition-colors @2xl:text-base group-hover/card:text-ink", entryTitleClass(isShown ?? true), isMuted && !isShown && "text-ink-faint")}>{title}</span>
          {summary && <span className="mt-1 line-clamp-4 text-pretty text-xs leading-[1.5] text-ink-subtle @2xl:text-sm">{summary}</span>}
        </button>
        {!hasFooter && quiet}
        {control && <div className="relative z-10 flex shrink-0 items-center">{control}</div>}
      </div>
      {hasFooter && (
        <div className="mt-auto flex min-h-4 min-w-0 items-center gap-3 pt-2 text-[11px] text-ink-faint @2xl:text-xs">
          {footer}
          {/* One place for both; touch, which always shows the actions, has them side by side */}
          <div className="ml-auto grid shrink-0 items-center justify-items-end [&>*]:col-start-1 [&>*]:row-start-1 [@media(hover:none)]:flex [@media(hover:none)]:gap-2">
            {quiet}
            {footerEnd && <span className={cn("transition-opacity", actions && "[@media(hover:hover)]:group-hover/card:opacity-0 [@media(hover:hover)]:peer-focus-within:opacity-0 [@media(hover:hover)]:peer-has-[[aria-expanded=true]]:opacity-0")}>{footerEnd}</span>}
          </div>
        </div>
      )}
    </div>
  )
}

/** The top row of a card's page: where the page belongs and its actions. */
export function LibraryPageHead({ place, actions }: { place?: ReactNode; actions?: ReactNode }) {
  return (
    <div className="flex h-9 shrink-0 items-center gap-1 pl-4 pr-2">
      <span className="min-w-0 flex-1 truncate text-xs text-ink-subtle">{place}</span>
      {actions}
    </div>
  )
}
