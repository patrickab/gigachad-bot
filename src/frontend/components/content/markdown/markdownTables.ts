// Pipe tables of a markdown source, and edits of one cell, row or column written back into that source.
// - Positions come from a real GFM parse, so fences, quotes and lists holding tables are read as the renderer reads them
// - An edit rewrites only the table lines it touches, every other character of the source stays
// - Trap: remark-math keeps a cell's `\|` inside `$…$` as LaTeX (a norm), text and code unescape it to `|`
import remarkGfm from "remark-gfm"
import remarkParse from "remark-parse"
import { unified } from "unified"

interface Span { start: number; end: number }

interface TableRow extends Span {
  /** Markdown source of each cell, trimmed. */
  cells: string[]
}

export interface SourceTable {
  /** Header first, without the delimiter row. */
  rows: TableRow[]
  align: (string | null)[]
}

export interface CellPosition { table: number; row: number; column: number }

interface SyntaxNode {
  type: string
  value?: string
  align?: (string | null)[]
  children?: SyntaxNode[]
  position?: { start: { offset?: number }; end: { offset?: number } }
}

const parser = unified().use(remarkParse).use(remarkGfm)
const MATH = /\$\$[^$]+\$\$|\$(?=\S)(?:\\\$|[^$])*?\S\$(?![\p{L}\p{N}_])/gu
const LINE_BREAK_TAG = /<br\s*\/?>/gi
const DELIMITERS: Record<string, string> = { left: ":---", center: ":---:", right: "---:" }

function spanOf(first: SyntaxNode, last = first): Span {
  return { start: first.position?.start.offset ?? 0, end: last.position?.end.offset ?? 0 }
}

/** The pipe tables of `source` in document order. Empty when it also holds raw HTML tables: rendered tables could then not be told apart. */
export function sourceTables(source: string): SourceTable[] {
  if (!source.includes("|")) return []
  const tables: SourceTable[] = []
  let hasHtmlTable = false
  const visit = (node: SyntaxNode): void => {
    if (node.type === "html" && /<table\b/i.test(node.value ?? "")) hasHtmlTable = true
    if (node.type !== "table") {
      node.children?.forEach(visit)
      return
    }
    const rows = (node.children ?? []).map((row) => ({
      ...spanOf(row),
      cells: (row.children ?? []).map((cell) => {
        const content = cell.children ?? []
        if (content.length === 0) return ""
        const { start, end } = spanOf(content[0], content.at(-1))
        return source.slice(start, end)
      }),
    }))
    tables.push({ rows, align: node.align ?? [] })
  }
  visit(parser.parse(source) as SyntaxNode)
  return hasHtmlTable ? [] : tables
}

/** Apply `text` to the parts of `value` outside math and `math` to the formulas. */
function mapAroundMath(value: string, text: (part: string) => string, math: (part: string) => string): string {
  let result = ""
  let end = 0
  for (const match of value.matchAll(MATH)) {
    result += text(value.slice(end, match.index)) + math(match[0])
    end = match.index + match[0].length
  }
  return result + text(value.slice(end))
}

/** A cell's source as it is edited: plain pipes, real line breaks. */
export function cellToText(cell: string): string {
  return mapAroundMath(cell, (part) => part.replace(/\\\|/g, "|").replace(LINE_BREAK_TAG, "\n"), (part) => part)
}

/** Edited text as a cell's source, which holds no bare pipe and no line break. */
export function textToCell(text: string): string {
  const escapePipe = (replacement: string) => (part: string) =>
    part.replace(/(\\*)\|/g, (match, slashes: string) => slashes.length % 2 === 1 ? match : slashes + replacement)
  return mapAroundMath(
    text.trim().replace(/\r\n?/g, "\n"),
    (part) => escapePipe("\\|")(part).replace(/\n/g, "<br>"),
    (part) => escapePipe("\\vert ")(part).replace(/\n/g, " "),
  )
}

const rowSource = (cells: string[]) => `| ${cells.join(" | ")} |`

/** The line under the header, without what quotes or indents it (`prefix`). */
function delimiterLine(source: string, table: SourceTable): Span & { prefix: string } {
  const lineStart = source.indexOf("\n", table.rows[0].end) + 1
  const lineEnd = source.indexOf("\n", lineStart)
  const prefix = /^[\s>]*/.exec(source.slice(lineStart, lineEnd === -1 ? undefined : lineEnd))![0]
  return { start: lineStart + prefix.length, end: lineEnd === -1 ? source.length : lineEnd, prefix }
}

/** Replace spans of `source`, given in ascending order. */
function splice(source: string, changes: (Span & { text: string })[]): string {
  return changes.reduceRight((result, { start, end, text }) => result.slice(0, start) + text + result.slice(end), source)
}

/** The row's cells, filled up to the header's width as the renderer does. */
function paddedCells(table: SourceTable, row: TableRow): string[] {
  return [...row.cells, ...Array<string>(Math.max(0, table.rows[0].cells.length - row.cells.length)).fill("")]
}

export function withCell(source: string, table: SourceTable, { row, column }: CellPosition, text: string): string {
  const target = table.rows[row]
  const cells = paddedCells(table, target)
  const cell = textToCell(text)
  if (cells[column] === cell) return source
  cells[column] = cell
  return splice(source, [{ start: target.start, end: target.end, text: rowSource(cells) }])
}

export function withRowAdded(source: string, table: SourceTable): string {
  const { prefix, end: delimiterEnd } = delimiterLine(source, table)
  const end = table.rows.length > 1 ? table.rows.at(-1)!.end : delimiterEnd
  return splice(source, [{ start: end, end, text: `\n${prefix}${rowSource(table.rows[0].cells.map(() => ""))}` }])
}

/** Rewrite every row by `change`, the delimiter row included. */
function withColumns(source: string, table: SourceTable, change: (cells: string[], filler: string) => string[]): string {
  const [header, ...body] = table.rows
  const rewrite = (row: TableRow) => ({ start: row.start, end: row.end, text: rowSource(change(paddedCells(table, row), "")) })
  const delimiters = change(header.cells.map((_, column) => DELIMITERS[table.align[column] ?? ""] ?? "---"), "---")
  return splice(source, [rewrite(header), { ...delimiterLine(source, table), text: rowSource(delimiters) }, ...body.map(rewrite)])
}

export function withColumnAdded(source: string, table: SourceTable): string {
  return withColumns(source, table, (cells, filler) => [...cells, filler])
}

/** Without the row at `position` if it is empty, else without its column if that is empty, else null. The header row and the last column stay. */
export function withoutEmptyLine(source: string, table: SourceTable, { row, column }: CellPosition): string | null {
  const target = table.rows[row]
  if (row > 0 && target.cells.every((cell) => cell === "")) {
    return splice(source, [{ start: source.lastIndexOf("\n", target.start), end: target.end, text: "" }])
  }
  if (table.rows[0].cells.length > 1 && table.rows.every((each) => !each.cells[column])) {
    return withColumns(source, table, (cells) => cells.filter((_, index) => index !== column))
  }
  return null
}
