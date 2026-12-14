// The analytics section: per session wave, the factory's `waves.table` as a sortable agent table with its per-role sums.
// - Columns, cell texts and sort live in ./waveAnalytics (no React); this file loads, draws and wires them
// - A row opens the agent's floating window by `WaveTableRow.id` (./agentWindow); without a window host rows are inert
// - A failed call (e.g. a factory release without `waves.table`) shows as that wave's error text
"use client"

import { useEffect, useState, type KeyboardEvent, type ReactNode } from "react"
import type { AgentType, RoleSum, WaveTable } from "agent-factory/answers"
import { ErrorText } from "@/components/ui/ErrorText"
import { callFactory } from "@/lib/backend/api"
import { useAgentWindow } from "./agentWindow"
import { nextWaveSort, roleSumCellText, sortedWaveRows, waveCellText, waveColumns, type WaveSort } from "./waveAnalytics"

const CELL = "whitespace-nowrap px-1.5 py-0.5 text-left"

type TableRead = { table: WaveTable } | { error: string } | null

function useWaveTable(wave: string): TableRead {
  const [result, setResult] = useState<{ wave: string; read: TableRead }>({ wave, read: null })
  useEffect(() => {
    let isCurrent = true
    callFactory<WaveTable>("waves.table", { wave }).then(
      (table) => { if (isCurrent) setResult({ wave, read: { table } }) },
      (error: unknown) => { if (isCurrent) setResult({ wave, read: { error: error instanceof Error ? error.message : String(error) } }) },
    )
    return () => { isCurrent = false }
  }, [wave])
  return result.wave === wave ? result.read : null
}

function WaveAgentsTable({ table }: { table: WaveTable }) {
  const openAgentWindow = useAgentWindow()
  const [sort, setSort] = useState<WaveSort>(null)
  const columns = waveColumns(table.rows)
  const rows = sortedWaveRows(table.rows, columns, sort)
  const roleSums = Object.entries(table.byRole) as [AgentType, RoleSum][]

  return (
    <div className="overflow-x-auto">
      <table aria-label={`Agents of ${table.tag}`} className="border-collapse">
        <thead>
          <tr>
            {columns.map((column) => {
              const direction = sort?.key === column.key ? sort.direction : null
              return (
                <th
                  key={column.key}
                  scope="col"
                  aria-sort={direction === null ? undefined : direction === "asc" ? "ascending" : "descending"}
                  onClick={() => setSort((latest) => nextWaveSort(latest, column.key))}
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
              {columns.map((column) => <td key={column.key} className={CELL}>{waveCellText(row, column)}</td>)}
            </tr>
          ))}
        </tbody>
        <tfoot className="text-ink-faint">
          {roleSums.map(([role, sum]) => (
            <tr key={role}>
              {columns.map((column) => <td key={column.key} className={CELL}>{roleSumCellText(role, sum, column)}</td>)}
            </tr>
          ))}
        </tfoot>
      </table>
    </div>
  )
}

function WaveSection({ wave }: { wave: { id: string; tag: string } }) {
  const read = useWaveTable(wave.id)
  return (
    <section aria-label={wave.tag} className="flex flex-col gap-1">
      <h3 className="px-1.5 text-ink">{wave.tag}</h3>
      {read === null && <p className="px-1.5 text-ink-muted">Loading…</p>}
      {read !== null && "error" in read && <ErrorText className="px-1.5">{read.error}</ErrorText>}
      {read !== null && "table" in read && (
        <>
          <WaveAgentsTable table={read.table} />
          <p className="px-1.5 text-ink-faint">{read.table.estimated}</p>
        </>
      )}
    </section>
  )
}

export function WaveAnalytics({ waves }: { waves: { id: string; tag: string }[] }): ReactNode {
  return (
    <div className="flex flex-col gap-3 font-mono text-xs text-ink-muted">
      {waves.map((wave) => <WaveSection key={wave.id} wave={wave} />)}
    </div>
  )
}
