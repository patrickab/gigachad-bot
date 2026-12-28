// The analytics page's table of each specification's inputs beside its outcome, sortable by column.
// A null reads "not recorded"; without specifications it renders nothing.
"use client"

import { useState, type ReactNode } from "react"
import type { SpecificationOutcome } from "agent-factory/answers"
import { formatRecorded, NOT_RECORDED } from "./InsightCharts"
import { CELL, FIGURE_CELL, SortableHead, sortedRows, type Sort, type SortValue } from "./sortableTable"
import { formatCost, formatDuration, formatTokens } from "@/lib/domain/factory"

type Column = { key: string; label: string; sortValue: (row: SpecificationOutcome) => SortValue; text: (row: SpecificationOutcome) => string }

const formatCount = (count: number): string => String(count)

function figureColumn(key: string, label: string, value: (row: SpecificationOutcome) => number | null, format: (value: number) => string): Column {
  return { key, label, sortValue: value, text: (row) => formatRecorded(value(row), format) }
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

export function SpecificationsTable({ specifications }: { specifications: SpecificationOutcome[] | null }): ReactNode {
  const [sort, setSort] = useState<Sort>(null)
  if (specifications === null || specifications.length === 0) return null
  const rows = sortedRows(specifications, COLUMNS, sort, (row, column) => column.sortValue(row))

  return (
    <div className="overflow-x-auto text-[10px]">
      <table aria-label="Specifications" className="border-collapse">
        <SortableHead columns={COLUMNS} sort={sort} setSort={setSort} />
        <tbody>
          {rows.map((row) => (
            <tr key={`${row.plan}/${row.id}`}>
              <td className={`${CELL} text-ink`}>{ID_COLUMN.text(row)}</td>
              {FIGURE_COLUMNS.map((column) => (
                <td key={column.key} className={FIGURE_CELL}>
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
