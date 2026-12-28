// The columns, cell texts and row sort of a wave's agents table (`waves.table`).
// An unknown value shows the unknown mark, a tool the agent never called an empty cell.
import { TIERS, type AgentType, type RoleSum, type SessionFigures, type WaveTableRow } from "agent-factory/answers"
import { sortedByValue, type SortDirection } from "./sortedByValue"
import { formatCost, formatTokens } from "@/lib/domain/factory"

type FigureSource = Pick<RoleSum, "figures" | "cost">
/** null: unknown; undefined: a tool never called. */
type Figure = number | null | undefined

type IdentityKey = "role" | "name" | "id" | "tier"

export type WaveColumn =
  | { key: IdentityKey; label: string }
  | { key: string; label: string; format: "tokens" | "cost"; figure: (source: FigureSource) => Figure }

export type WaveSort = { key: string; direction: SortDirection } | null

const IDENTITY_COLUMNS: WaveColumn[] = [
  { key: "role", label: "role" },
  { key: "name", label: "name" },
  { key: "id", label: "id" },
  { key: "tier", label: "tier" },
]

function tokenColumn(key: string, label: string, read: (figures: SessionFigures) => Figure): WaveColumn {
  return { key, label, format: "tokens", figure: ({ figures }) => (figures === null ? null : read(figures)) }
}

const KIND_COLUMNS: WaveColumn[] = [
  tokenColumn("output.total", "out", (figures) => figures.output.total),
  tokenColumn("output.reasoning", "out reasoning", (figures) => figures.output.reasoning),
  tokenColumn("output.toolArguments", "out tool args", (figures) => figures.output.toolArguments),
  tokenColumn("output.text", "out text", (figures) => figures.output.text),
  tokenColumn("input.total", "in", (figures) => figures.input.total),
  tokenColumn("input.cacheRead", "in cache read", (figures) => figures.input.cacheRead),
  tokenColumn("input.cacheWrite", "in cache write", (figures) => figures.input.cacheWrite),
  tokenColumn("input.uncached", "in uncached", (figures) => figures.input.uncached),
]

const COST_COLUMN: WaveColumn = { key: "cost", label: "cost", format: "cost", figure: ({ cost }) => cost }

function toolColumns(tool: string): WaveColumn[] {
  return [
    tokenColumn(`tool.${tool}.out`, `${tool} out`, (figures) => figures.tools[tool]?.outTokens),
    tokenColumn(`tool.${tool}.in`, `${tool} in`, (figures) => figures.tools[tool]?.inTokens),
  ]
}

export function waveColumns(rows: readonly WaveTableRow[]): WaveColumn[] {
  const tools = [...new Set(rows.flatMap((row) => Object.keys(row.figures?.tools ?? {})))].sort()
  return [...IDENTITY_COLUMNS, ...KIND_COLUMNS, ...tools.flatMap(toolColumns), COST_COLUMN]
}

function cellValue(row: WaveTableRow, column: WaveColumn): string | number | Figure {
  if (column.key === "tier") return row.tier === null ? null : TIERS.indexOf(row.tier)
  return "figure" in column ? column.figure(row) : row[column.key]
}

function figureText(column: WaveColumn & { format: "tokens" | "cost" }, figure: Figure): string {
  if (figure === undefined) return ""
  return column.format === "cost" ? formatCost(figure) : formatTokens(figure)
}

export function waveCellText(row: WaveTableRow, column: WaveColumn): string {
  if ("figure" in column) return figureText(column, column.figure(row))
  return row[column.key] ?? ""
}

export function roleSumCellText(role: AgentType, sum: RoleSum, column: WaveColumn): string {
  if ("figure" in column) return figureText(column, column.figure(sum))
  return column.key === "role" ? `${role} · ${sum.count}` : ""
}

export function nextWaveSort(sort: WaveSort, key: string): WaveSort {
  const isAscendingHere = sort?.key === key && sort.direction === "asc"
  return { key, direction: isAscendingHere ? "desc" : "asc" }
}

/** Unknown and absent values sort last in both directions. */
export function sortedWaveRows(rows: readonly WaveTableRow[], columns: readonly WaveColumn[], sort: WaveSort): WaveTableRow[] {
  const column = columns.find((candidate) => candidate.key === sort?.key)
  if (sort === null || column === undefined) return [...rows]
  return sortedByValue(rows, (row) => cellValue(row, column) ?? null, sort.direction)
}
