// The tree look shared by the Plans tab's plan tree (features/factory/panel/PlanTree.tsx) and the Docs tab's map tree
// (features/factory/panel/FactoryDocs.tsx): 1 px guides with elbows from parent to child, a mark slot per row (a status glyph or a
// chevron), the row's frame and label typography, and right-aligned fixed-width meta columns.
// - A row's guides are absolutely placed: its frame must be `relative` (TREE_ROW is) and as tall as its lines
// - Guides of the levels above run over the row's full height, so they pass through multi-line rows and detail blocks
// - Meta columns are sized in `ch` of the 9 px monospace meta text, so a column lines up across rows and its header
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
/** Room between a mark or chevron and the row's text. */
const TEXT_GAP_PX = 4

/** A row's frame: `relative` for its guides, a hover tint and a keyboard focus ring. */
export const TREE_ROW = "relative w-full text-left hover:bg-hover focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted"
/** A row's label text; the caller adds its ink. */
export const TREE_LABEL_TEXT = "truncate font-sans text-[10px]"
/** The meta columns' text: small, monospace, tabular. */
export const TREE_META_TEXT = "font-mono tabular-nums text-[9px] text-ink-muted"

/** Where a row sits in the tree: its depth, whether it is its parent's last child, and which guides of the levels above run on. */
export interface Placement { depth: number; isLast: boolean; continues: readonly boolean[] }

export const ROOT_PLACEMENT: Placement = { depth: 0, isLast: true, continues: [] }

export function childPlacement(parent: Placement, isLast: boolean): Placement {
  const continues = parent.depth === 0 ? [] : [...parent.continues, !parent.isLast]
  return { depth: parent.depth + 1, isLast, continues }
}

/** Where a row's text starts after `slots` mark-wide slots (its mark, a chevron). */
export const textStartPx = (slots: number) => slots * INDENT_PX + TEXT_GAP_PX

/** The x of the guide below the mark of `level`: the mark's middle. */
const guideX = (level: number) => level * INDENT_PX + INDENT_PX / 2

const GUIDE = "absolute bg-ink-faint"

/** The guides of the levels above that run on, over the full height of the enclosing `relative` box. */
export function TreeContinuingGuides({ continues }: { continues: readonly boolean[] }) {
  return <>{continues.map((runsOn, level) => runsOn && <span key={level} className={cn(GUIDE, "inset-y-0 w-px")} style={{ left: guideX(level) }} />)}</>
}

/** A chevron that turns while its row is open. */
export function TreeChevron({ isOpen }: { isOpen: boolean }) {
  return <ChevronRight aria-hidden className={cn("h-3 w-3 text-ink-faint transition-transform", isOpen && "rotate-90")} />
}

/** A row's mark (a status glyph, a chevron), centred in the slot at `depth`; with `label` it is an image of that name. */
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

/**
 * A row's tree marks, placed over the whole row: the guides of the levels above, the elbow into its mark slot, the
 * guide down to its children, its `mark` (a TreeMark), and an optional `chevron` after the mark (its box also covers
 * the mark, as a toggle's hit area).
 */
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

/** A right-aligned meta column: its key, its header and its width in characters of the meta text. */
export interface TreeMetaColumn<Key extends string = string> { key: Key; header: string; chars: number }

/** A value in its column's fixed-width, right-aligned cell, so it lines up with the same cell of the other rows. */
function TreeMetaSlot({ column, children }: { column: TreeMetaColumn; children: ReactNode }) {
  return <span data-column={column.key} className="inline-block shrink-0 text-right" style={{ width: `${column.chars}ch` }}>{children}</span>
}

/**
 * A row's meta values, or the columns' headers when `texts` is omitted, right-aligned in their columns.
 * `cell` names the box (`data-cell`); `style` places it, e.g. its height or grid cell.
 */
export function TreeMeta<Key extends string>({ columns, texts, cell, style }: {
  columns: readonly TreeMetaColumn<Key>[]
  texts?: Record<Key, ReactNode>
  cell: string
  style?: CSSProperties
}) {
  const isHeader = texts === undefined
  return (
    <span data-cell={cell} style={style}
      className={cn(TREE_META_TEXT, "flex items-center justify-end overflow-hidden whitespace-pre pr-1", isHeader && "text-ink-faint")}>
      {columns.map((column) => <TreeMetaSlot key={column.key} column={column}>{isHeader ? column.header : texts[column.key]}</TreeMetaSlot>)}
    </span>
  )
}
