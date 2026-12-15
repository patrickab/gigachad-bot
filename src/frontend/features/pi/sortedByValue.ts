// Stable sort of table rows by one sortable value; shared by the Factory sidebar's tables.
// - A null value sorts last in both directions

import type { SortDirection } from "./agentsTable"

/** Stable; null values last in both directions. */
export function sortedByValue<Row>(rows: readonly Row[], sortValue: (row: Row) => string | number | null, direction: SortDirection): Row[] {
  const sign = direction === "asc" ? 1 : -1
  return [...rows].sort((left, right) => {
    const leftValue = sortValue(left)
    const rightValue = sortValue(right)
    if (leftValue === null || rightValue === null) return (leftValue === null ? 1 : 0) - (rightValue === null ? 1 : 0)
    if (leftValue === rightValue) return 0
    return (leftValue < rightValue ? -1 : 1) * sign
  })
}
