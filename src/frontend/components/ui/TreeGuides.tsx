// The parts of a tree drawn as rows: guides from parent to child, a mark per row, and meta columns that line up across the rows.
// Guides and marks fill the closest `relative` box, so each row's frame has to be one, as `TREE_ROW` is.
"use client"

import type { CSSProperties, ReactNode } from "react"
import { ChevronRight } from "lucide-react"
import { cn } from "@/lib/utils"

/** One indentation level: also the width of a row's mark slot. */
export const INDENT_PX = 12
/** One line of a row. */
export const TREE_LINE_HEIGHT_PX = 20
/** Below a mark's middle: where the guide down to a row's children starts. */
const MARK_HALF_PX = 6
const TEXT_GAP_PX = 4

/** A row's frame. */
export const TREE_ROW = "relative w-full text-left hover:bg-hover"
/** A row's label text; the caller adds its ink. */
export const TREE_LABEL_TEXT = "truncate font-sans text-[10px]"
export const TREE_META_TEXT = "font-mono tabular-nums text-[9px] text-ink-muted"

/** Where a row sits in the tree; `continues` tells per level above whether its guide runs on past the row. */
export interface Placement { depth: number; isLast: boolean; continues: readonly boolean[] }

export const ROOT_PLACEMENT: Placement = { depth: 0, isLast: true, continues: [] }

export function childPlacement(parent: Placement, isLast: boolean): Placement {
  const continues = parent.depth === 0 ? [] : [...parent.continues, !parent.isLast]
  return { depth: parent.depth + 1, isLast, continues }
}

/** Where a row's text starts after `slots` mark-wide slots (its mark, a chevron). */
export const textStartPx = (slots: number) => slots * INDENT_PX + TEXT_GAP_PX

const guideX = (level: number) => level * INDENT_PX + INDENT_PX / 2

const GUIDE = "absolute bg-ink-faint"

/** The guides of the levels above, for a block below a row that has no mark of its own. */
export function TreeContinuingGuides({ continues }: { continues: readonly boolean[] }) {
  return <>{continues.map((runsOn, level) => runsOn && <span key={level} className={cn(GUIDE, "inset-y-0 w-px")} style={{ left: guideX(level) }} />)}</>
}

/** For rows laid out in the flow: a guide down a whole `relative` block, below the mark whose slot starts at `left`. */
export function TreeGuide({ left }: { left: number }) {
  return <span aria-hidden className={cn(GUIDE, "inset-y-0 w-px")} style={{ left: left + INDENT_PX / 2 }} />
}

/** From the parent's guide to a `relative` row that starts at its own mark; the last child also ends the guide. */
export function TreeElbow({ isLast }: { isLast: boolean }) {
  const style = { left: -INDENT_PX / 2 }
  return <>
    {isLast && <span aria-hidden className={cn(GUIDE, "top-0 h-1/2 w-px")} style={style} />}
    <span aria-hidden className={cn(GUIDE, "top-1/2 h-px")} style={{ ...style, width: INDENT_PX / 2 }} />
  </>
}

/** From below the mark of a `relative` row down to its children. */
export function TreeStem() {
  return <span aria-hidden className={cn(GUIDE, "bottom-0 w-px")} style={{ left: INDENT_PX / 2, top: `calc(50% + ${MARK_HALF_PX}px)` }} />
}

/** A chevron that turns while its row is open. */
export function TreeChevron({ isOpen }: { isOpen: boolean }) {
  return <ChevronRight aria-hidden className={cn("h-3 w-3 text-ink-faint transition-transform", isOpen && "rotate-90")} />
}

/** A row's mark, e.g. a status glyph, centred in the slot at `depth`; with `label` it is an image of that name. */
export function TreeMark({ depth, lineHeight = TREE_LINE_HEIGHT_PX, label, className, children }: {
  depth: number
  lineHeight?: number
  label?: string
  className?: string
  children: ReactNode
}) {
  const style: CSSProperties = { left: depth * INDENT_PX, top: 0, width: INDENT_PX, height: lineHeight }
  return (
    <span role={label === undefined ? undefined : "img"} aria-label={label} style={style}
      className={cn("absolute flex items-center justify-center text-[10px]", className)}>
      {children}
    </span>
  )
}

/** All a row shows left of its text: guides, its `mark` (a `TreeMark`) and a `chevron`, whose box also covers the mark. */
export function TreeLead({ placement, mark, hasChildrenShown = false, chevron, lineHeight = TREE_LINE_HEIGHT_PX }: {
  placement: Placement
  mark?: ReactNode
  hasChildrenShown?: boolean
  chevron?: ReactNode
  lineHeight?: number
}) {
  const { depth, isLast, continues } = placement
  const elbowLevel = depth - 1
  const middlePx = lineHeight / 2
  return (
    <>
      <TreeContinuingGuides continues={continues} />
      {depth > 0 && (
        <>
          <span className={cn(GUIDE, "top-0 w-px")} style={{ left: guideX(elbowLevel), height: isLast ? middlePx : "100%" }} />
          <span className={cn(GUIDE, "h-px")} style={{ left: guideX(elbowLevel), top: middlePx, width: INDENT_PX / 2 }} />
        </>
      )}
      {hasChildrenShown && <span className={cn(GUIDE, "bottom-0 w-px")} style={{ left: guideX(depth), top: middlePx + MARK_HALF_PX }} />}
      {mark}
      {chevron && (
        <span className="absolute flex items-center justify-end" style={{ left: depth * INDENT_PX, top: 0, width: 2 * INDENT_PX, height: lineHeight }}>
          {chevron}
        </span>
      )}
    </>
  )
}

/** A right-aligned meta column, `chars` characters wide. */
export interface TreeMetaColumn<Key extends string = string> { key: Key; header: string; chars: number }

interface TreeMetaProps<Key extends string> {
  columns: readonly TreeMetaColumn<Key>[]
  /** Names the box in `data-cell`. */
  cell: string
  style?: CSSProperties
}

function TreeMetaCells<Key extends string>({ columns, cell, style, className, renderCell }: TreeMetaProps<Key> & {
  className?: string
  renderCell: (column: TreeMetaColumn<Key>) => ReactNode
}) {
  return (
    <span data-cell={cell} style={style} className={cn(TREE_META_TEXT, "flex items-center justify-end overflow-hidden whitespace-pre pr-1", className)}>
      {columns.map((column) => (
        <span key={column.key} data-column={column.key} className="inline-block shrink-0 text-right" style={{ width: `${column.chars}ch` }}>{renderCell(column)}</span>
      ))}
    </span>
  )
}

/** A row's meta values, each in its column. */
export function TreeMetaValues<Key extends string>({ texts, ...props }: TreeMetaProps<Key> & { texts: Record<Key, ReactNode> }) {
  return <TreeMetaCells {...props} renderCell={(column) => texts[column.key]} />
}

/** The headers of the meta columns, lined up with the values below. */
export function TreeMetaHeaders<Key extends string>(props: TreeMetaProps<Key>) {
  return <TreeMetaCells {...props} className="text-ink-faint" renderCell={(column) => column.header} />
}
