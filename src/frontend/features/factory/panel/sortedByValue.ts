// Sorts the factory tables' rows by one value of each.

export type SortDirection = "asc" | "desc"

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
