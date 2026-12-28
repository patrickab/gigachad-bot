/**
 * A notebook as one plain text for Neovim, and the way back: every cell starts with a `# %%` line (percent format),
 * markdown and raw cells are commented out, outputs are left out.
 */
import { applyNotebookOps, diffMatchedNotebooks, notebookOf, type NotebookCellContent, type SharedNotebookLike } from "./notebookSync"

type CellSource = { cell_type: string; source: string | readonly string[] }

export interface TextCell {
  cell_type: "code" | "markdown" | "raw"
  source: string
}

/** The line that starts a cell. Must agree with `is_marker` of neovim_setup.lua (tests/support/notebook_text_cases.json). */
const CELL_MARKER = /^# %%(?:$|[ \t\r\v\f])/

const joined = (source: string | readonly string[]) => (typeof source === "string" ? source : source.join(""))

function markerOf(cellType: string): string {
  if (cellType === "markdown") return "# %% [markdown]"
  if (cellType === "raw") return "# %% [raw]"
  return "# %%"
}

function bodyOf(cellType: string, source: string): string {
  if (cellType === "code" || !source) return source
  return source.split("\n").map((line) => (!line ? "#" : CELL_MARKER.test(`# ${line}`) ? `#${line}` : `# ${line}`)).join("\n")
}

export function notebookToText(cells: readonly CellSource[]): string {
  if (cells.length === 0) return ""
  const blocks = cells.map(({ cell_type, source }) => {
    const body = bodyOf(cell_type, joined(source))
    return body ? `${markerOf(cell_type)}\n${body}` : markerOf(cell_type)
  })
  return `${blocks.join("\n\n")}\n`
}

export function modelText(model: SharedNotebookLike): string {
  return notebookToText(model.cells.map((cell) => ({ cell_type: cell.cell_type, source: cell.getSource() })))
}

function kindOf(marker: string): TextCell["cell_type"] {
  const rest = marker.slice(4).trim()
  if (rest.startsWith("[markdown]") || rest.startsWith("[md]")) return "markdown"
  if (rest.startsWith("[raw]")) return "raw"
  return "code"
}

const uncomment = (line: string) => (line.startsWith("# ") ? line.slice(2) : line.startsWith("#") ? line.slice(1) : line)

function withoutTrailingBlanks(lines: string[]): string[] {
  let end = lines.length
  while (end > 0 && !lines[end - 1].trim()) end--
  return lines.slice(0, end)
}

/** The cells of `text` with the 1-based line each starts on. */
function scan(text: string): (TextCell & { line: number })[] {
  const lines = text.split("\n")
  if (text.endsWith("\n")) lines.pop()
  const cells: (TextCell & { line: number; body: string[] })[] = []
  const preamble: string[] = []
  lines.forEach((line, index) => {
    // A code line that reads as a marker splits its cell, as in jupytext
    if (CELL_MARKER.test(line)) cells.push({ cell_type: kindOf(line), source: "", line: index + 1, body: [] })
    else (cells.at(-1)?.body ?? preamble).push(line)
  })
  if (preamble.some((line) => line.trim())) cells.unshift({ cell_type: "code", source: "", line: 1, body: preamble })
  return cells.map(({ cell_type, line, body }) => {
    const kept = withoutTrailingBlanks(body)
    return { cell_type, line, source: (cell_type === "code" ? kept : kept.map(uncomment)).join("\n") }
  })
}

/** The cells of a percent text. Text before the first marker is a code cell when it is not blank. */
export function parseNotebookText(text: string): TextCell[] {
  return scan(text).map(({ cell_type, source }) => ({ cell_type, source }))
}

/** Index of the cell of `text` that holds the 1-based `line` (its marker or body), 0 before the first marker, null when the text has no cells. */
export function cellAtLine(text: string, line: number): number | null {
  const cells = scan(text)
  if (cells.length === 0) return null
  let index = 0
  cells.forEach((cell, at) => { if (cell.line <= line) index = at })
  return index
}

type Pair = [number, number]

/** Longest common subsequence of `a[aFrom, aTo)` and `b[bFrom, bTo)` as index pairs in order. */
function longestCommonSubsequence<A, B>(a: A[], b: B[], [aFrom, aTo, bFrom, bTo]: number[], equal: (x: A, y: B) => boolean): Pair[] {
  const [n, m] = [aTo - aFrom, bTo - bFrom]
  const lengths = Array.from({ length: n + 1 }, () => new Array<number>(m + 1).fill(0))
  for (let i = n - 1; i >= 0; i--) {
    for (let j = m - 1; j >= 0; j--) {
      lengths[i][j] = equal(a[aFrom + i], b[bFrom + j]) ? lengths[i + 1][j + 1] + 1 : Math.max(lengths[i + 1][j], lengths[i][j + 1])
    }
  }
  const pairs: Pair[] = []
  for (let i = 0, j = 0; i < n && j < m;) {
    if (equal(a[aFrom + i], b[bFrom + j])) pairs.push([aFrom + i++, bFrom + j++])
    else if (lengths[i + 1][j] >= lengths[i][j + 1]) i++
    else j++
  }
  return pairs
}

/** The ranges `[aFrom, aTo, bFrom, bTo]` between the `pairs`, empty ones left out. */
function gapsOf(pairs: Pair[], [aFrom, aTo, bFrom, bTo]: number[]): number[][] {
  const gaps: number[][] = []
  let [a, b] = [aFrom, bFrom]
  for (const [i, j] of [...pairs, [aTo, bTo] as Pair]) {
    if (i > a || j > b) gaps.push([a, i, b, j])
    ;[a, b] = [i + 1, j + 1]
  }
  return gaps
}

/** Share of common lines in two sources, 0 to 1. */
function similarity(a: string, b: string): number {
  const [left, right] = [a.split("\n"), b.split("\n")]
  const counts = new Map<string, number>()
  for (const line of left) counts.set(line, (counts.get(line) ?? 0) + 1)
  let common = 0
  for (const line of right) {
    const count = counts.get(line) ?? 0
    if (count > 0) {
      common++
      counts.set(line, count - 1)
    }
  }
  return (2 * common) / (left.length + right.length)
}

const isSameCell = (a: TextCell, b: TextCell) => a.cell_type === b.cell_type && a.source === b.source
const MIN_SIMILARITY = 0.5
const isSimilarCell = (a: TextCell, b: TextCell) => a.cell_type === b.cell_type && similarity(a.source, b.source) >= MIN_SIMILARITY

/** Pairs of the identical cells that `pairs` leaves unmatched, wherever they are. */
function movedCells(old: TextCell[], next: TextCell[], pairs: Pair[]): Pair[] {
  const matchedNext = new Set(pairs.map(([, j]) => j))
  const freeOld = new Set(old.keys())
  for (const [i] of pairs) freeOld.delete(i)
  const moved: Pair[] = []
  next.forEach((cell, j) => {
    if (matchedNext.has(j)) return
    const from = [...freeOld].find((i) => isSameCell(old[i], cell))
    if (from === undefined) return
    freeOld.delete(from)
    moved.push([from, j])
  })
  return moved
}

/**
 * Pairs `[old index, new index]` of the cells that stay: identical ones in order, then identical ones that moved,
 * then similar ones of the same type, then same-type cells at the same place in a gap of equal size.
 */
function matchCells(old: TextCell[], next: TextCell[]): Pair[] {
  const all = [0, old.length, 0, next.length]
  const inOrder = longestCommonSubsequence(old, next, all, isSameCell)
  const moved = movedCells(old, next, inOrder)
  const movedOld = new Set(moved.map(([i]) => i))
  const movedNext = new Set(moved.map(([, j]) => j))
  const pairs = [...inOrder, ...moved]
  for (const [oldFrom, oldTo, nextFrom, nextTo] of gapsOf(inOrder, all)) {
    const oldIndexes = [...old.keys()].slice(oldFrom, oldTo).filter((i) => !movedOld.has(i))
    const nextIndexes = [...next.keys()].slice(nextFrom, nextTo).filter((j) => !movedNext.has(j))
    const gap = [0, oldIndexes.length, 0, nextIndexes.length]
    const similar = longestCommonSubsequence(oldIndexes, nextIndexes, gap, (i, j) => isSimilarCell(old[i], next[j]))
    pairs.push(...similar.map(([a, b]): Pair => [oldIndexes[a], nextIndexes[b]]))
    for (const [aFrom, aTo, bFrom, bTo] of gapsOf(similar, gap)) {
      if (aTo - aFrom !== bTo - bFrom) continue
      for (let k = 0; k < aTo - aFrom; k++) {
        const [i, j] = [oldIndexes[aFrom + k], nextIndexes[bFrom + k]]
        if (old[i].cell_type === next[j].cell_type) pairs.push([i, j])
      }
    }
  }
  return pairs
}

function newCell({ cell_type, source }: TextCell): NotebookCellContent {
  const cell: NotebookCellContent = { cell_type, source, metadata: {} }
  if (cell_type === "code") Object.assign(cell, { outputs: [], execution_count: null })
  return cell
}

/**
 * Make `model` hold the cells of `text`, in its order. A cell that stays, moves or is edited keeps its id, metadata and outputs,
 * one the text splits keeps them on its first part.
 */
export function applyNotebookText(model: SharedNotebookLike, text: string): void {
  const current = notebookOf(model)
  const next = parseNotebookText(text)
  // The model's cells as the text shows them, so one the user did not touch matches exactly
  const old = current.cells.flatMap((cell, cellIndex) => {
    const parts = parseNotebookText(notebookToText([cell]))
    return parts.map((part, partIndex) => ({ ...part, cell, cellIndex, isFirstPart: partIndex === 0, isSplit: parts.length > 1 }))
  })
  const matched = new Map(matchCells(old, next).map(([i, j]) => [j, old[i]]))
  const incoming = next.map((textCell, index) => {
    const match = matched.get(index)
    if (!match?.isFirstPart) return { key: `new ${index}`, cell: newCell(textCell) }
    // The text drops trailing blank lines: an untouched cell keeps its own source
    const isUnchanged = !match.isSplit && textCell.source === match.source
    return { key: `cell ${match.cellIndex}`, cell: isUnchanged ? match.cell : { ...match.cell, source: textCell.source } }
  })
  const currentKeys = current.cells.map((_, index) => `cell ${index}`)
  const keys = { base: currentKeys, current: currentKeys, incoming: incoming.map(({ key }) => key) }
  applyNotebookOps(model, diffMatchedNotebooks(current, current, { ...current, cells: incoming.map(({ cell }) => cell) }, keys))
}
