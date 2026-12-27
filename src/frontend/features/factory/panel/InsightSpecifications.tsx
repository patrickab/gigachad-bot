// The analytics page's specifications table (contract insights-metrics-ui): each specification's inputs beside its outcome.
// - All waves only; renders nothing without specifications (`specifications` of the `insights` answer, null for one wave)
// - Every figure is the answer's: this file formats and sorts, it computes nothing
// - The answer has no specification title: a row shows its id, its plan on hover; the map shows its current files, the
//   other states on hover
// - A header click sorts ascending, then descending, then back to the answer's order; nulls sort last in both directions
// - A null (inputs not recorded, a wave still running) reads NOT_RECORDED (./InsightCharts), never 0
"use client"

import { useState, type ReactNode } from "react"
import type { SpecificationOutcome } from "agent-factory/answers"
import { formatRecorded, NOT_RECORDED } from "./InsightCharts"
import { sortedByValue } from "./sortedByValue"
import { formatCost, formatDuration, formatTokens } from "@/lib/domain/factory"

type SortValue = string | number | null
type Column = { key: string; label: string; sortValue: (row: SpecificationOutcome) => SortValue; text: (row: SpecificationOutcome) => string }
type Sort = { key: string; direction: "asc" | "desc" } | null

const CELL = "whitespace-nowrap px-1.5 py-0.5 text-left font-sans"
const FIGURE_CELL = "whitespace-nowrap px-1.5 py-0.5 text-right font-mono tabular-nums"
const formatCount = (count: number): string => String(count)

function figureColumn(key: string, label: string, value: (row: SpecificationOutcome) => number | null, format: (value: number) => string): Column {
  return { key, label, sortValue: value, text: (row) => formatRecorded(value(row), format) }
}

function mapTitle(row: SpecificationOutcome): string | undefined {
  const map = row.inputs?.repo.map
  return map && `current ${map.current}, check ${map.check}, stale ${map.stale}, unexplored ${map.unexplored}`
}

const ID_COLUMN: Column = { key: "id", label: "Specification", sortValue: (row) => row.id, text: (row) => row.id }

const FIGURE_COLUMNS: Column[] = [
  figureColumn("requirements", "Requirements", (row) => row.inputs?.requirements ?? null, formatCount),
  figureColumn("textChars", "Text", (row) => row.inputs?.textChars ?? null, formatTokens),
  { key: "estimate", label: "Estimate", sortValue: (row) => row.inputs?.estimate ?? null, text: (row) => row.inputs?.estimate ?? NOT_RECORDED },
  figureColumn("sourceFiles", "Repo files", (row) => row.inputs?.repo.sourceFiles ?? null, formatCount),
  figureColumn("sourceChars", "Repo chars", (row) => row.inputs?.repo.sourceChars ?? null, formatTokens),
  figureColumn("mapCurrent", "Map current", (row) => row.inputs?.repo.map.current ?? null, formatCount),
  figureColumn("cost", "Cost", (row) => row.cost, formatCost),
  figureColumn("durationMs", "Duration", (row) => row.durationMs, formatDuration),
  figureColumn("waves", "Waves", (row) => row.waves, formatCount),
  figureColumn("rounds", "Rounds", (row) => row.rounds, formatCount),
  figureColumn("tasks", "Tasks", (row) => row.tasks, formatCount),
]

const COLUMNS = [ID_COLUMN, ...FIGURE_COLUMNS]

/** Ascending, then descending, then off. */
function nextSort(sort: Sort, key: string): Sort {
  if (sort?.key !== key) return { key, direction: "asc" }
  return sort.direction === "asc" ? { key, direction: "desc" } : null
}

function sortedRows(rows: readonly SpecificationOutcome[], sort: Sort): SpecificationOutcome[] {
  const column = COLUMNS.find((candidate) => candidate.key === sort?.key)
  if (sort === null || column === undefined) return [...rows]
  return sortedByValue(rows, column.sortValue, sort.direction)
}

export function SpecificationsTable({ specifications }: { specifications: SpecificationOutcome[] | null }): ReactNode {
  const [sort, setSort] = useState<Sort>(null)
  if (specifications === null || specifications.length === 0) return null
  const rows = sortedRows(specifications, sort)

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
            <tr key={`${row.plan}/${row.id}`}>
              <td className={`${CELL} text-ink`} title={row.plan}>{ID_COLUMN.text(row)}</td>
              {FIGURE_COLUMNS.map((column) => (
                <td key={column.key} className={FIGURE_CELL} title={column.key === "mapCurrent" ? mapTitle(row) : undefined}>
                  {column.text(row)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
