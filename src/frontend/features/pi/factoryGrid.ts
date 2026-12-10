/**
 * The factory grid: lays out the factory's server-built `tree` as monospace grid lines.
 *
 * - Consumes `FactoryTree` (`waves.list`): a header line, then the groups `now`, `plans`, `history`, each a section of
 *   tree lines (`now` always, the others only with rows; `now` and `plans` open by default)
 * - One set of column widths over the header and the lines of every open group, so columns align across groups
 * - Computes no row, mark, count, sum or fact: the factory answers them; it only formats and lays them out
 */
import {
  FACTORY_TREE_GROUPS, type FactoryTree, type FactoryTreeCount, type FactoryTreeDetail, type FactoryTreeGroup, type FactoryTreeMark,
  type FactoryTreeHeader, type FactoryTreeRow, type FactoryTreeRowKind, formatCost, formatDuration,
} from "@/lib/domain/factory"

/** Characters between two cells. */
export const GRID_GAP_CH = 2

const NAME_WIDTH_PERCENTILE = 0.9

const GROUP_LABELS: Record<FactoryTreeGroup, string> = { now: "Now", plans: "Plans", history: "History" }
const GROUP_OPEN_BY_DEFAULT: Record<FactoryTreeGroup, boolean> = { now: true, plans: true, history: false }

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
  /** The conventional `type(scope)` title prefix, drawn in its own column. */
  prefix: string
  /** Description, step and facts joined. */
  description: string
  cost: string
  status: string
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
  prefix: number
  cost: number
  status: number
}

/** One group of the tree as a section: its label, its top-level row count and, while open, its lines. */
export interface GridGroup {
  /** Also its key in `toggled`: row ids start with `<group>/`, so they never equal it. */
  group: FactoryTreeGroup
  label: string
  count: number
  /** null: the group has no rows, nothing to open. */
  open: boolean | null
  /** [] while closed. */
  lines: GridLine[]
}

export interface FactoryGrid {
  header: GridLine
  groups: GridGroup[]
  widths: GridWidths
}

/** `formatDuration`'s text; "" for no time. */
export function timeText(ms: number | null): string {
  return ms === null ? "" : formatDuration(ms)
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

/** The Pi widget's line: `last 10 plans · $0.93/task · all-in $1.53/task · 2m57s/task · throughput 2m34s/task`. */
export function headerDescription(header: FactoryTreeHeader): string {
  const { costPerTask, allInCostPerTask, timePerTask, planTimePerTask, averagedPlans } = header
  const hasPerTaskNumber = [costPerTask, allInCostPerTask, timePerTask, planTimePerTask].some((value) => value !== null)
  return joinNonEmpty([
    hasPerTaskNumber ? `last ${averagedPlans} ${averagedPlans === 1 ? "plan" : "plans"}` : "",
    costPerTask === null ? "" : `${formatCost(costPerTask)}/task`,
    allInCostPerTask === null ? "" : `all-in ${formatCost(allInCostPerTask)}/task`,
    timePerTask === null ? "" : `${formatDuration(timePerTask)}/task`,
    planTimePerTask === null ? "" : `throughput ${formatDuration(planTimePerTask)}/task`,
  ])
}

function headerLine(tree: FactoryTree): GridLine {
  const { header } = tree
  return {
    id: "header", kind: "header", lead: "", open: null, mark: null,
    time: "", context: "", tier: "", count: null,
    type: "", name: "Factory", prefix: "", description: headerDescription(header),
    cost: formatCost(header.cost), status: `${header.active} active`, detail: null,
  }
}

function rowLine(row: FactoryTreeRow, treeMarks: string, open: boolean | null): GridLine {
  const twisty = open === null ? "" : open ? "▾ " : "▸ "
  const description = joinNonEmpty([row.description, row.step, ...row.facts])
  return {
    id: row.id, kind: row.kind, lead: treeMarks + twisty, open, mark: row.mark,
    time: timeText(row.time), context: contextText(row.context), tier: row.tier ?? "",
    count: row.count === null ? null : countText(row.count),
    type: row.type ?? "", name: row.name, prefix: row.prefix, description,
    cost: row.cost === null ? "" : formatCost(row.cost), status: row.status,
    detail: row.detail,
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
    type: longest((line) => line.type), name: percentileNameWidth(lines), prefix: longest((line) => line.prefix),
    cost: longest((line) => line.cost), status: longest((line) => line.status),
  }
}

function groupOf(tree: FactoryTree, group: FactoryTreeGroup, toggled: ReadonlySet<string>): GridGroup {
  const rows = tree[group]
  const open = rows.length === 0 ? null : GROUP_OPEN_BY_DEFAULT[group] !== toggled.has(group)
  const lines = open ? rowLines(rows, null, toggled) : []
  return { group, label: GROUP_LABELS[group], count: rows.length, open, lines }
}

/**
 * The header and the groups to draw: `now` always (empty: the factory is idle), `plans` and `history` only with rows.
 * `toggled`: ids of the rows and groups whose open state is the opposite of their default.
 */
export function gridOfTree(tree: FactoryTree, toggled: ReadonlySet<string>): FactoryGrid {
  const header = headerLine(tree)
  const groups = FACTORY_TREE_GROUPS
    .map((group) => groupOf(tree, group, toggled))
    .filter((group) => group.group === "now" || group.count > 0)
  const shownLines = [header, ...groups.flatMap((group) => group.lines)]
  return { header, groups, widths: widthsOf(shownLines) }
}
