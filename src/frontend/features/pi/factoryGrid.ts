/**
 * The factory grid: lays out the factory's server-built `tree` as monospace grid lines.
 *
 * - Consumes `FactoryTree` (`waves.list`), formats its cells and computes column widths
 * - Computes no row, mark, count, sum or fact: the factory answers them
 */
import { formatCost } from "@/features/pi/subagents"
import type { FactoryTree, FactoryTreeCount, FactoryTreeDetail, FactoryTreeMark, FactoryTreeRow, FactoryTreeRowKind } from "@/lib/domain/factory"

/** Characters between two cells. */
export const GRID_GAP_CH = 2

const NAME_WIDTH_PERCENTILE = 0.9

/** The header or one tree row the open state shows. Every text cell is "" when empty. */
export interface GridLine {
  /** "header" for the header, else the tree row's id. */
  id: string
  kind: FactoryTreeRowKind | "header"
  /** Tree marks then twisty: "│  └─ ▸ "; top-level rows have no tree marks. */
  lead: string
  /** null: the row has no rows. */
  open: boolean | null
  mark: FactoryTreeMark | null
  time: string
  context: string
  tier: string
  /** Drawn in place of context and tier. */
  count: string | null
  type: string
  /** Whole; the cell cuts it. */
  name: string
  description: string
  cost: string
  status: string
  isDim: boolean
  detail: FactoryTreeDetail | null
}

/** Column widths in characters (the grid is monospace), over the lines shown. */
export interface GridWidths {
  lead: number
  time: number
  context: number
  tier: number
  type: number
  name: number
  cost: number
  status: number
}

export interface FactoryGrid {
  lines: GridLine[]
  widths: GridWidths
}

/** `42s`, `8m`, `1h05m`; "" for no time, `0s` for zero. */
export function timeText(ms: number | null): string {
  if (ms === null) return ""
  const minutes = Math.floor(ms / 60_000)
  if (minutes < 1) return `${Math.max(0, Math.floor(ms / 1000))}s`
  return minutes < 60 ? `${minutes}m` : `${Math.floor(minutes / 60)}h${String(minutes % 60).padStart(2, "0")}m`
}

export function contextText(tokens: number | null): string {
  return tokens === null ? "" : `${Math.round(tokens / 1000)}k`
}

function countText(count: FactoryTreeCount): string {
  return `${count.done}/${count.total} ${count.of}`
}

/** HH:MM in local time. */
export function clockText(iso: string): string {
  const date = new Date(iso)
  return `${String(date.getHours()).padStart(2, "0")}:${String(date.getMinutes()).padStart(2, "0")}`
}

/** Day and 24-hour time in European order, e.g. `29.11. 16:05`: rows of several days stay readable when sorted. */
export function dayClockText(iso: string): string {
  const date = new Date(iso)
  return `${String(date.getDate()).padStart(2, "0")}.${String(date.getMonth() + 1).padStart(2, "0")}. ${clockText(iso)}`
}

function joinNonEmpty(parts: readonly string[]): string {
  return parts.filter((part) => part !== "").join(" · ")
}

function headerLine(tree: FactoryTree): GridLine {
  const { header } = tree
  const costPerTask = header.costPerTask === null ? "" : `${formatCost(header.costPerTask)}/task`
  const timePerTask = header.timePerTask === null ? "" : `${timeText(header.timePerTask)}/task`
  const pending = header.pending === undefined || header.pending.goals === 0 ? "" : `${header.pending.goals} pending (${header.pending.plans.join(", ")})`
  return {
    id: "header", kind: "header", lead: "", open: null, mark: null,
    time: timeText(header.time), context: "", tier: "", count: countText(header.count),
    type: "plan", name: "Factory", description: joinNonEmpty([costPerTask, timePerTask, pending]),
    cost: formatCost(header.cost), status: `${header.active} active`, isDim: false, detail: null,
  }
}

function rowLine(row: FactoryTreeRow, treeMarks: string, open: boolean | null): GridLine {
  const twisty = open === null ? "" : open ? "▾ " : "▸ "
  const description = joinNonEmpty([row.description, row.at === null ? "" : clockText(row.at), ...row.facts])
  return {
    id: row.id, kind: row.kind, lead: treeMarks + twisty, open, mark: row.mark,
    time: timeText(row.time), context: contextText(row.context), tier: row.tier ?? "",
    count: row.count === null ? null : countText(row.count),
    type: row.type ?? "", name: row.name, description,
    cost: row.cost === null ? "" : formatCost(row.cost), status: row.status,
    isDim: row.kind === "planned", detail: row.detail,
  }
}

/** Depth-first lines of `rows`; `prefix` is the carried tree marks, null at the top level. */
function rowLines(rows: readonly FactoryTreeRow[], prefix: string | null, toggled: ReadonlySet<string>): GridLine[] {
  return rows.flatMap((row, index) => {
    const isLast = index === rows.length - 1
    const treeMarks = prefix === null ? "" : prefix + (isLast ? "└─ " : "├─ ")
    const hasRows = row.rows.length > 0
    const open = hasRows ? row.open !== toggled.has(row.id) : null
    const line = rowLine(row, treeMarks, open)
    if (!open) return [line]
    const childPrefix = prefix === null ? "" : prefix + (isLast ? "   " : "│  ")
    return [line, ...rowLines(row.rows, childPrefix, toggled)]
  })
}

function codePointLength(text: string): number {
  return [...text].length
}

function percentileNameWidth(lines: readonly GridLine[]): number {
  const lengths = lines.map((line) => codePointLength(line.name)).filter((length) => length > 0).sort((a, b) => a - b)
  if (lengths.length === 0) return 0
  return lengths[Math.ceil(NAME_WIDTH_PERCENTILE * lengths.length) - 1]
}

function widthsOf(lines: readonly GridLine[]): GridWidths {
  const longest = (cell: (line: GridLine) => string) => Math.max(0, ...lines.map((line) => codePointLength(cell(line))))
  const context = longest((line) => line.context)
  const widestCount = longest((line) => line.count ?? "")
  const tier = Math.max(longest((line) => line.tier), widestCount - context - GRID_GAP_CH)
  return {
    lead: longest((line) => line.lead), time: longest((line) => line.time), context, tier,
    type: longest((line) => line.type), name: percentileNameWidth(lines),
    cost: longest((line) => line.cost), status: longest((line) => line.status),
  }
}

/** `toggled`: ids of the rows whose open state is the opposite of the row's `open`. */
export function gridOfTree(tree: FactoryTree, toggled: ReadonlySet<string>): FactoryGrid {
  const lines = [headerLine(tree), ...rowLines(tree.rows, null, toggled)]
  return { lines, widths: widthsOf(lines) }
}
