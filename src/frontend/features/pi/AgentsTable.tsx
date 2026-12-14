// The factory's agents table: sortable, hideable and reorderable columns, the view kept in localStorage.
// - Cell texts, sort and view parsing live in ./agentsTable (no React); this file only draws and wires them
// - Unknown times and costs (null in the answer) show the unknown mark, never 0
// - A row opens its agent's window by handle (./agentWindow); without a window host rows are inert
"use client"

import { useState, type DragEvent, type KeyboardEvent, type MouseEvent } from "react"
import { useStoredJson } from "@/hooks/useStoredJson"
import { type FactoryAgentFoot, type FactoryAgentTable, formatDuration } from "@/lib/domain/factory"
import {
  AGENT_COLUMN_LABELS,
  AGENTS_TABLE_STORAGE_KEY,
  type AgentColumn,
  cellText,
  hiddenToggled,
  moved,
  parseAgentsTableView,
  sortedBy,
  sortedRows,
} from "./agentsTable"
import { useAgentWindow } from "./agentWindow"
import { formatCost } from "./subagents"

const CELL = "whitespace-nowrap px-1.5 py-0.5 text-left"

function footText(foot: FactoryAgentFoot, column: AgentColumn): string {
  if (column === "type") return `${foot.type} · ${foot.count}`
  if (column === "time") return formatDuration(foot.time)
  if (column === "cost") return formatCost(foot.cost)
  return ""
}

export function AgentsTable({ agents }: { agents: FactoryAgentTable }) {
  const openAgentWindow = useAgentWindow()
  const [view, updateView] = useStoredJson(AGENTS_TABLE_STORAGE_KEY, parseAgentsTableView)
  const [dragged, setDragged] = useState<AgentColumn | null>(null)
  const shown = view.order.filter((column) => !view.hidden.includes(column))
  const hiddenInOrder = view.order.filter((column) => view.hidden.includes(column))
  const rows = sortedRows(agents.rows, view.sort)

  const hide = (event: MouseEvent, column: AgentColumn) => {
    event.preventDefault()
    if (shown.length > 1) updateView((latest) => hiddenToggled(latest, column))
  }
  const drop = (event: DragEvent, target: AgentColumn) => {
    event.preventDefault()
    if (dragged !== null) updateView((latest) => moved(latest, dragged, target))
    setDragged(null)
  }

  return (
    <div className="font-mono text-xs text-ink-muted">
      <table aria-label="Agents" className="border-collapse">
        <thead>
          <tr>
            {shown.map((column) => {
              const direction = view.sort?.column === column ? view.sort.direction : null
              return (
                <th
                  key={column}
                  scope="col"
                  draggable
                  aria-sort={direction === null ? undefined : direction === "asc" ? "ascending" : "descending"}
                  onClick={() => updateView((latest) => sortedBy(latest, column))}
                  onContextMenu={(event) => hide(event, column)}
                  onDragStart={() => setDragged(column)}
                  onDragOver={(event) => event.preventDefault()}
                  onDrop={(event) => drop(event, column)}
                  className={`${CELL} cursor-pointer select-none font-normal text-ink-faint hover:bg-hover`}
                >
                  {AGENT_COLUMN_LABELS[column]}
                  {direction !== null && (direction === "asc" ? " ▲" : " ▼")}
                </th>
              )
            })}
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr
              key={row.id}
              {...(openAgentWindow && {
                tabIndex: 0,
                "aria-label": `Open ${row.id}`,
                onClick: () => openAgentWindow(row.id),
                onKeyDown: (event: KeyboardEvent<HTMLTableRowElement>) => {
                  if (event.key === "Enter") openAgentWindow(row.id)
                },
                className: "cursor-pointer hover:bg-hover focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-faint",
              })}
            >
              {shown.map((column) => <td key={column} className={CELL}>{cellText(row, column)}</td>)}
            </tr>
          ))}
        </tbody>
        <tfoot className="text-ink-faint">
          {agents.foot.map((foot) => (
            <tr key={foot.type}>
              {shown.map((column) => <td key={column} className={CELL}>{footText(foot, column)}</td>)}
            </tr>
          ))}
        </tfoot>
      </table>
      {hiddenInOrder.length > 0 && (
        <div className="flex flex-wrap gap-1 px-1.5 py-0.5">
          {hiddenInOrder.map((column) => (
            <button key={column} type="button" onClick={() => updateView((latest) => hiddenToggled(latest, column))} className="rounded px-1 text-ink-faint hover:bg-hover">
              {AGENT_COLUMN_LABELS[column]}
            </button>
          ))}
        </div>
      )}
    </div>
  )
}
