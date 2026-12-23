// Read-only table whose headers sort the shown rows: ascending, descending, as written. The markdown itself never changes.
"use client"

import { Children, createContext, useContext, useMemo, useState, type ComponentProps, type ReactNode } from "react"
import type { Components } from "streamdown"

/** The part of a hast node this file reads. */
interface HastNode { type: string; tagName?: string; value?: string; children?: HastNode[]; properties?: Record<string, unknown> }
interface Sort { column: number; descending: boolean }
interface TableSort { sort: Sort | null; headers: HastNode[]; toggle: (column: number) => void }

const MIN_ROWS = 3
const TableSortContext = createContext<TableSort | null>(null)
const collator = new Intl.Collator(undefined, { numeric: true, sensitivity: "base" })
const NUMBER_PATTERN = /^[^\d\w]*([-−+]?\d[\d,]*(?:\.\d+)?(?:e[-+]?\d+)?)/i

const elementsOf = (node: HastNode | undefined, ...names: string[]) => (node?.children ?? []).filter((child) => names.includes(child.tagName ?? ""))

function textOf(node: HastNode | undefined): string {
  if (!node) return ""
  if (node.type === "text") return node.value ?? ""
  return (node.children ?? []).map(textOf).join("")
}

function numberIn(text: string): number | null {
  const match = NUMBER_PATTERN.exec(text)
  return match ? Number(match[1].replace(/,/g, "").replace("−", "-")) : null
}

/** Numbers by value (`1,200 ms`, `45%`), other text by language, empty cells last in both directions. */
export function compareCells(a: string, b: string, descending: boolean): number {
  if (a === "" || b === "") return Number(a === "") - Number(b === "")
  const [x, y] = [numberIn(a), numberIn(b)]
  const order = x !== null && y !== null && x !== y ? x - y : collator.compare(a, b)
  return descending ? -order : order
}

type TableProps = ComponentProps<"table"> & { node?: unknown }

function SortableTable({ node, children, ...props }: TableProps) {
  const [sort, setSort] = useState<Sort | null>(null)
  // SAFETY: Streamdown passes the element's hast node, of which only the fields of `HastNode` are read
  const table = node as HastNode | undefined
  const value = useMemo<TableSort | null>(() => {
    const isSortable = elementsOf(elementsOf(table, "tbody")[0], "tr").length >= MIN_ROWS
    if (!isSortable) return null
    return {
      sort,
      headers: elementsOf(elementsOf(elementsOf(table, "thead")[0], "tr")[0], "th"),
      toggle: (column) => setSort((current) => current?.column !== column ? { column, descending: false } : current.descending ? null : { column, descending: true }),
    }
  }, [table, sort])
  return (
    <div className="gc-markdown-table-wrap">
      <TableSortContext.Provider value={value}><table {...props}>{children}</table></TableSortContext.Provider>
    </div>
  )
}

function SortableBody({ node, children, ...props }: ComponentProps<"tbody"> & { node?: unknown }) {
  const sort = useContext(TableSortContext)?.sort
  let rows: ReactNode = children
  if (sort) {
    const texts = elementsOf(node as HastNode, "tr").map((row) => textOf(elementsOf(row, "td", "th")[sort.column]).trim())
    const shown = Children.toArray(children).filter((child) => typeof child !== "string")
    if (shown.length === texts.length) {
      rows = shown.map((row, index) => ({ row, text: texts[index] })).sort((a, b) => compareCells(a.text, b.text, sort.descending)).map(({ row }) => row)
    }
  }
  return <tbody {...props}>{rows}</tbody>
}

function SortableHeader({ node, children, ...props }: ComponentProps<"th"> & { node?: unknown }) {
  const table = useContext(TableSortContext)
  const column = table?.headers.indexOf(node as HastNode) ?? -1
  if (!table || column < 0) return <th {...props}>{children}</th>
  const order = table.sort?.column === column ? (table.sort.descending ? "descending" : "ascending") : undefined
  return (
    <th {...props} aria-sort={order}>
      <span role="button" tabIndex={0} className="gc-markdown-sort" onClick={() => { if (window.getSelection()?.isCollapsed !== false) table.toggle(column) }}
        onKeyDown={(event) => {
          if (event.key !== "Enter" && event.key !== " ") return
          event.preventDefault()
          table.toggle(column)
        }}>{children}</span>
    </th>
  )
}

export const SORTABLE_TABLE_COMPONENTS: Components = { table: SortableTable, tbody: SortableBody, th: SortableHeader }
