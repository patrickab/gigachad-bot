// A sortable, filterable table over plain records, the `Table` of plugin pages (`features/plugins/hostApi.ts`).
// - Its props are a contract with written plugins: add, never rename
// - Missing values sort last in both directions
"use client"

import { useMemo, useState, type ReactNode } from "react"
import { ArrowDown, ArrowUp } from "lucide-react"

type Row = Record<string, unknown>
type Sort = { key: string; descending: boolean }

export interface DataTableColumn<R extends Row = Row> {
  key: string
  /** Header text, the key by default. */
  label?: string
  /** Cell content, the value as text by default. */
  render?: (value: unknown, row: R) => ReactNode
}

export interface DataTableProps<R extends Row = Row> {
  rows: readonly R[]
  /** The columns in order, a bare key for a plain one. Every key of the rows by default. */
  columns?: readonly (string | DataTableColumn<R>)[]
  /** Initial order: a column's key, with a leading `-` for descending. */
  sort?: string
  /** Show a field that keeps the rows containing its text. */
  filter?: boolean
  onRowClick?: (row: R) => void
}

const isMissing = (value: unknown) => value === null || value === undefined || value === ""

function cellText(value: unknown): string {
  if (isMissing(value)) return "–"
  if (typeof value === "number" && !Number.isInteger(value)) return String(Number(value.toPrecision(5)))
  return typeof value === "object" ? JSON.stringify(value) : String(value)
}

function compare(a: unknown, b: unknown): number {
  if (typeof a === "number" && typeof b === "number") return a - b
  return cellText(a).localeCompare(cellText(b), undefined, { numeric: true })
}

function sortedRows<R extends Row>(rows: readonly R[], { key, descending }: Sort): R[] {
  return [...rows].sort((first, second) => {
    const [a, b] = [first[key], second[key]]
    if (isMissing(a) || isMissing(b)) return Number(isMissing(a)) - Number(isMissing(b))
    return descending ? compare(b, a) : compare(a, b)
  })
}

export function DataTable<R extends Row>({ rows, columns, sort: initialSort, filter = false, onRowClick }: DataTableProps<R>) {
  const [sort, setSort] = useState<Sort | null>(initialSort ? { key: initialSort.replace(/^-/, ""), descending: initialSort.startsWith("-") } : null)
  const [query, setQuery] = useState("")
  const shownColumns = useMemo<DataTableColumn<R>[]>(
    () => (columns ?? [...new Set(rows.flatMap((row) => Object.keys(row)))]).map((column) => typeof column === "string" ? { key: column } : column),
    [columns, rows],
  )
  const shownRows = useMemo(() => {
    const needle = query.trim().toLowerCase()
    const kept = needle ? rows.filter((row) => shownColumns.some(({ key }) => cellText(row[key]).toLowerCase().includes(needle))) : rows
    return sort ? sortedRows(kept, sort) : kept
  }, [rows, shownColumns, query, sort])
  const isNumeric = useMemo(
    () => new Set(shownColumns.filter(({ key }) => rows.some((row) => typeof row[key] === "number") && rows.every((row) => isMissing(row[key]) || typeof row[key] === "number")).map(({ key }) => key)),
    [rows, shownColumns],
  )
  const align = (key: string) => isNumeric.has(key) ? "text-right tabular-nums" : "text-left"

  return (
    <div className="flex flex-col gap-2">
      {filter && <div className="flex items-center justify-between gap-3">
        <input value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Filter" aria-label="Filter rows"
          className="w-56 rounded-md bg-surface-elevated px-2 py-1 text-xs text-ink placeholder:text-ink-faint focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted" />
        <span className="text-xs text-ink-faint">{shownRows.length === rows.length ? rows.length : `${shownRows.length} of ${rows.length}`}</span>
      </div>}
      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-xs">
          <thead>
            <tr className="border-b border-divider">
              {shownColumns.map(({ key, label }) => {
                const direction = sort?.key === key ? (sort.descending ? "descending" : "ascending") : undefined
                return (
                  <th key={key} aria-sort={direction} className={`whitespace-nowrap px-2 py-1.5 font-medium text-ink-subtle ${align(key)}`}>
                    <button type="button" onClick={() => setSort({ key, descending: direction === "ascending" })}
                      className="inline-flex items-center gap-1 hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted">
                      {label ?? key}
                      {direction && (direction === "descending" ? <ArrowDown className="h-3 w-3" /> : <ArrowUp className="h-3 w-3" />)}
                    </button>
                  </th>
                )
              })}
            </tr>
          </thead>
          <tbody>
            {shownRows.map((row, index) => (
              <tr key={index} onClick={onRowClick && (() => onRowClick(row))} tabIndex={onRowClick ? 0 : undefined}
                onKeyDown={onRowClick && ((event) => { if (event.key === "Enter" && event.target === event.currentTarget) onRowClick(row) })}
                className={`border-b border-divider/50 ${onRowClick ? "cursor-pointer hover:bg-hover focus-visible:bg-hover focus-visible:outline-none" : ""}`}>
                {shownColumns.map(({ key, render }) => (
                  <td key={key} className={`px-2 py-1.5 align-top text-ink ${align(key)}`}>{render ? render(row[key], row) : cellText(row[key])}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
        {shownRows.length === 0 && <p className="py-6 text-center text-xs text-ink-faint">{rows.length === 0 ? "No rows" : "No matches"}</p>}
      </div>
    </div>
  )
}
