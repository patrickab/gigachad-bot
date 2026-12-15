// The Analytics tab's specifications table (contract insights-metrics-ui): each specification's inputs beside its outcome.
// - All waves only; renders nothing for one wave or without specifications
// - Every figure is the answer's `metrics.specifications`: this file formats and sorts, it computes nothing
// - A header click sorts ascending, then descending, then back to the answer's order; nulls sort last in both directions
// - A null reads NOT_RECORDED (./InsightCharts), never 0
"use client"

import { useState, type ReactNode } from "react"
import type { InsightsMetrics, SpecificationOutcome } from "@/lib/domain/factoryInsights"
import type { OpenAgentWindow } from "./agentWindow"
import { formatRecorded, formatShare, NOT_RECORDED } from "./InsightCharts"
import { formatCost, formatDuration, formatTokens } from "./subagents"

type SortValue = string | number | null
type Column = { key: string; label: string; sortValue: (row: SpecificationOutcome) => SortValue; text: (row: SpecificationOutcome) => string }
type Sort = { key: string; direction: "asc" | "desc" } | null

const CELL = "whitespace-nowrap px-1.5 py-0.5 text-left font-sans"
const FIGURE_CELL = "whitespace-nowrap px-1.5 py-0.5 text-right font-mono tabular-nums"
const formatCount = (count: number): string => String(count)

function figureColumn(key: string, label: string, value: (row: SpecificationOutcome) => number | null, format: (value: number) => string): Column {
  return { key, label, sortValue: value, text: (row) => formatRecorded(value(row), format) }
}

const TITLE_COLUMN: Column = { key: "title", label: "Specification", sortValue: (row) => row.title, text: (row) => row.title }

const FIGURE_COLUMNS: Column[] = [
  figureColumn("requirements", "Requirements", (row) => row.requirements, formatCount),
  figureColumn("textChars", "Text", (row) => row.textChars, formatTokens),
  { key: "estimate", label: "Estimate", sortValue: (row) => row.estimate, text: (row) => row.estimate ?? NOT_RECORDED },
  figureColumn("repoLines", "Repo lines", (row) => row.repoLines, formatTokens),
  figureColumn("mapCoverage", "Map", (row) => row.map?.coverage ?? null, formatShare),
  figureColumn("cost", "Cost", (row) => row.cost, formatCost),
  figureColumn("durationMs", "Duration", (row) => row.durationMs, formatDuration),
  figureColumn("rounds", "Rounds", (row) => row.rounds, formatCount),
  figureColumn("tasks", "Tasks", (row) => row.tasks, formatCount),
]

const COLUMNS = [TITLE_COLUMN, ...FIGURE_COLUMNS]

/** Ascending, then descending, then off. */
function nextSort(sort: Sort, key: string): Sort {
  if (sort?.key !== key) return { key, direction: "asc" }
  return sort.direction === "asc" ? { key, direction: "desc" } : null
}

/** Stable; nulls last in both directions. */
function sortedRows(rows: readonly SpecificationOutcome[], sort: Sort): SpecificationOutcome[] {
  const column = COLUMNS.find((candidate) => candidate.key === sort?.key)
  if (sort === null || column === undefined) return [...rows]
  const sign = sort.direction === "asc" ? 1 : -1
  return [...rows].sort((left, right) => {
    const leftValue = column.sortValue(left)
    const rightValue = column.sortValue(right)
    if (leftValue === null || rightValue === null) return (leftValue === null ? 1 : 0) - (rightValue === null ? 1 : 0)
    if (leftValue === rightValue) return 0
    return (leftValue < rightValue ? -1 : 1) * sign
  })
}

export function SpecificationsTable({ metrics, isAllWaves }: { metrics: InsightsMetrics; isAllWaves: boolean; openAgentWindow: OpenAgentWindow | null }): ReactNode {
  const [sort, setSort] = useState<Sort>(null)
  if (!isAllWaves || metrics.specifications.length === 0) return null
  const rows = sortedRows(metrics.specifications, sort)

  return (
    <div className="overflow-x-auto text-[10px]">
      <table aria-label="Specifications" className="border-collapse">
        <thead>
          <tr>
            {COLUMNS.map((column) => {
              const direction = sort?.key === column.key ? sort.direction : null
              return (
                <th
                  key={column.key}
                  scope="col"
                  aria-sort={direction === null ? undefined : direction === "asc" ? "ascending" : "descending"}
                  onClick={() => setSort((latest) => nextSort(latest, column.key))}
                  className={`${CELL} cursor-pointer select-none font-normal text-ink-faint hover:bg-hover`}
                >
                  {column.label}
                  {direction !== null && (direction === "asc" ? " ▲" : " ▼")}
                </th>
              )
            })}
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={`${row.plan}/${row.specification}`}>
              <td className={`${CELL} text-ink`} title={`${row.plan} ${row.specification}`}>{TITLE_COLUMN.text(row)}</td>
              {FIGURE_COLUMNS.map((column) => <td key={column.key} className={FIGURE_CELL}>{column.text(row)}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
