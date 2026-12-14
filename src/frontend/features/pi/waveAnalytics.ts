/**
 * Wave analytics table model (no React): the columns of a `waves.table` answer, their cell texts and the row sort.
 *
 * - Values are the answer's as given: nothing summed or derived; the per-role sums are the answer's `byRole`
 * - null is unknown (no session files, unknown cost): the unknown mark; a tool the agent never called: an empty cell
 * - Tool columns are the tools any row called, by name; the sort and formatting follow ./agentsTable and ./subagents
 */
import { TIERS, type AgentType, type RoleSum, type SessionFigures, type WaveTableRow } from "agent-factory/answers"
import type { SortDirection } from "./agentsTable"
import { formatCost, formatTokens } from "./subagents"

/** A row or a role's sum: what the figure columns read. */
type FigureSource = Pick<RoleSum, "figures" | "cost">
/** null: unknown; undefined: no such figure (a tool never called). */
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

/** Identity, tokens by kind, tokens by each tool a row called (by name), cost. */
export function waveColumns(rows: readonly WaveTableRow[]): WaveColumn[] {
  const tools = [...new Set(rows.flatMap((row) => Object.keys(row.figures?.tools ?? {})))].sort()
  return [...IDENTITY_COLUMNS, ...KIND_COLUMNS, ...tools.flatMap(toolColumns), COST_COLUMN]
}

/** The value a column sorts by: tiers by rank (small < big < huge), everything else as shown. */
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

/** A role's sum under `column`: the role with its count, its figures, nothing under name, id and tier. */
export function roleSumCellText(role: AgentType, sum: RoleSum, column: WaveColumn): string {
  if ("figure" in column) return figureText(column, column.figure(sum))
  return column.key === "role" ? `${role} · ${sum.count}` : ""
}

/** Another column or none -> asc; same column asc -> desc; desc -> asc. */
export function nextWaveSort(sort: WaveSort, key: string): WaveSort {
  const isAscendingHere = sort?.key === key && sort.direction === "asc"
  return { key, direction: isAscendingHere ? "desc" : "asc" }
}

/** Stable; unknown and absent values last in both directions; a sort by a column not in `columns` keeps the answer's order. */
export function sortedWaveRows(rows: readonly WaveTableRow[], columns: readonly WaveColumn[], sort: WaveSort): WaveTableRow[] {
  const column = columns.find((candidate) => candidate.key === sort?.key)
  if (sort === null || column === undefined) return [...rows]
  const sign = sort.direction === "asc" ? 1 : -1
  return [...rows].sort((left, right) => {
    const leftValue = cellValue(left, column) ?? null
    const rightValue = cellValue(right, column) ?? null
    if (leftValue === null || rightValue === null) return (leftValue === null ? 1 : 0) - (rightValue === null ? 1 : 0)
    if (leftValue === rightValue) return 0
    return (leftValue < rightValue ? -1 : 1) * sign
  })
}
