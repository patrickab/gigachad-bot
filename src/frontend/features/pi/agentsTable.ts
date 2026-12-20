/**
 * Agents table model: columns, cell texts, sort, hidden columns and order of the stored view (no React); `tier` is the agent's launch's.
 *
 * - An agent's null `time` or `usage` is unknown: its cell shows the unknown mark, never 0 or blank
 */
import { DEVICE_SETTINGS } from "@/lib/settings/deviceSettings"
import { type FactoryAgentRow, formatDuration } from "@/lib/domain/factory"
import { sortedByValue } from "./sortedByValue"
import { formatCost } from "./subagents"

export const AGENT_COLUMNS = ["started", "time", "type", "tier", "wave", "cost", "context", "cacheHit", "status"] as const
export type AgentColumn = (typeof AGENT_COLUMNS)[number]

export const AGENT_COLUMN_LABELS: Record<AgentColumn, string> = {
  started: "started",
  time: "time",
  type: "type",
  tier: "tier",
  wave: "wave",
  cost: "cost",
  context: "context",
  cacheHit: "cache hit",
  status: "status",
}

export type SortDirection = "asc" | "desc"

export interface AgentsTableView {
  /** null: rows as answered (first call first). */
  sort: { column: AgentColumn; direction: SortDirection } | null
  hidden: AgentColumn[]
  /** Always a permutation of AGENT_COLUMNS. */
  order: AgentColumn[]
}

export const AGENTS_TABLE_STORAGE_KEY = DEVICE_SETTINGS.agentsTable.key

function isColumn(value: unknown): value is AgentColumn {
  return typeof value === "string" && (AGENT_COLUMNS as readonly string[]).includes(value)
}

function uniqueColumns(raw: unknown): AgentColumn[] {
  if (!Array.isArray(raw)) return []
  return [...new Set(raw.filter(isColumn))]
}

function parseSort(raw: unknown): AgentsTableView["sort"] {
  if (typeof raw !== "object" || raw === null) return null
  const { column, direction } = raw as Record<string, unknown>
  const isDirection = direction === "asc" || direction === "desc"
  return isColumn(column) && isDirection ? { column, direction } : null
}

/** A stored value made valid: unknown or repeated ids dropped, missing columns appended in default order, a bad sort null. */
export function parseAgentsTableView(raw: unknown): AgentsTableView {
  if (typeof raw !== "object" || raw === null || Array.isArray(raw)) return { sort: null, hidden: [], order: [...AGENT_COLUMNS] }
  const stored = raw as Record<string, unknown>
  const storedOrder = uniqueColumns(stored.order)
  const missing = AGENT_COLUMNS.filter((column) => !storedOrder.includes(column))
  return { sort: parseSort(stored.sort), hidden: uniqueColumns(stored.hidden), order: [...storedOrder, ...missing] }
}

/** Another column or none -> asc; same column asc -> desc; desc -> asc. */
export function sortedBy(view: AgentsTableView, column: AgentColumn): AgentsTableView {
  const isAscendingHere = view.sort?.column === column && view.sort.direction === "asc"
  return { ...view, sort: { column, direction: isAscendingHere ? "desc" : "asc" } }
}

export function hiddenToggled(view: AgentsTableView, column: AgentColumn): AgentsTableView {
  const hidden = view.hidden.includes(column) ? view.hidden.filter((other) => other !== column) : [...view.hidden, column]
  return { ...view, hidden }
}

/** `column` takes the place of `before` in `order`; the others keep their relative order. */
export function moved(view: AgentsTableView, column: AgentColumn, before: AgentColumn): AgentsTableView {
  if (column === before) return view
  const targetIndex = view.order.indexOf(before)
  const others = view.order.filter((other) => other !== column)
  others.splice(targetIndex, 0, column)
  return { ...view, order: others }
}

function sortValue(row: FactoryAgentRow, column: AgentColumn): string | number | null {
  if (column === "cost") return row.usage?.cost ?? null
  if (column === "tier") return row.agent?.tier ?? null
  return row[column]
}

/** Stable; null values last in both directions. */
export function sortedRows(rows: readonly FactoryAgentRow[], sort: AgentsTableView["sort"]): FactoryAgentRow[] {
  if (sort === null) return [...rows]
  return sortedByValue(rows, (row) => sortValue(row, sort.column), sort.direction)
}

function contextText(tokens: number | null): string {
  return tokens === null ? "" : `${Math.round(tokens / 1000)}k`
}

/** Day and 24-hour time in European order, e.g. `29.11. 16:05`: rows of several days stay readable when sorted. */
function dayClockText(iso: string): string {
  const date = new Date(iso)
  const twoDigits = (value: number) => String(value).padStart(2, "0")
  return `${twoDigits(date.getDate())}.${twoDigits(date.getMonth() + 1)}. ${twoDigits(date.getHours())}:${twoDigits(date.getMinutes())}`
}

export function cellText(row: FactoryAgentRow, column: AgentColumn): string {
  switch (column) {
    case "started": return dayClockText(row.started)
    case "time": return formatDuration(row.time)
    case "wave": return row.wave ?? ""
    case "cost": return formatCost(row.usage?.cost)
    case "context": return contextText(row.context)
    case "cacheHit": return row.cacheHit === null ? "" : `${Math.round(row.cacheHit * 100)}%`
    case "tier": return row.agent?.tier ?? ""
    default: return row[column]
  }
}
