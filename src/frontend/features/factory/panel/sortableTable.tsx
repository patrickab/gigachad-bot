// What the analytics page's tables share: cell classes, a head that sorts by its columns, and the sorting itself.
// A press on a column sorts ascending, the next descending, the third returns to the answer's order.
"use client"

import type { Dispatch, ReactNode, SetStateAction } from "react"

interface SortableColumn { key: string; label: string }
export type Sort = { key: string; direction: "asc" | "desc" } | null
export type SortValue = string | number | null

export const CELL = "whitespace-nowrap px-1.5 py-0.5 text-left"
export const FIGURE_CELL = "whitespace-nowrap px-1.5 py-0.5 text-right font-mono tabular-nums"

const SORT_STATES = {
  asc: { ariaSort: "ascending", arrow: " ▲" },
  desc: { ariaSort: "descending", arrow: " ▼" },
} as const

function nextSort(sort: Sort, key: string): Sort {
  if (sort?.key !== key) return { key, direction: "asc" }
  return sort.direction === "asc" ? { key, direction: "desc" } : null
}

export function SortableHead({ columns, sort, setSort }: {
  columns: readonly SortableColumn[]
  sort: Sort
  setSort: Dispatch<SetStateAction<Sort>>
}): ReactNode {
  return (
    <thead>
      <tr>
        {columns.map(({ key, label }) => {
          const sortState = sort?.key === key ? SORT_STATES[sort.direction] : null
          return (
            <th
              key={key}
              scope="col"
              aria-sort={sortState?.ariaSort}
              onClick={() => setSort((latest) => nextSort(latest, key))}
              className={`${CELL} cursor-pointer select-none font-normal text-ink-faint hover:bg-hover`}
            >
              {label}
              {sortState?.arrow}
            </th>
          )
        })}
      </tr>
    </thead>
  )
}

/** Stable; null values last in both directions. */
export function sortedRows<Row, Column extends SortableColumn>(
  rows: readonly Row[],
  columns: readonly Column[],
  sort: Sort,
  sortValue: (row: Row, column: Column) => SortValue,
): Row[] {
  const column = columns.find((candidate) => candidate.key === sort?.key)
  if (sort === null || column === undefined) return [...rows]
  const sign = sort.direction === "asc" ? 1 : -1
  return [...rows].sort((left, right) => {
    const leftValue = sortValue(left, column)
    const rightValue = sortValue(right, column)
    if (leftValue === null || rightValue === null) return (leftValue === null ? 1 : 0) - (rightValue === null ? 1 : 0)
    if (leftValue === rightValue) return 0
    return (leftValue < rightValue ? -1 : 1) * sign
  })
}
