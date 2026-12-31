/**
 * Reads and writes notebook files (nbformat), merges a change made on disk into the notebook open in the editor,
 * and tells which of the user's cell texts a stored notebook lacks.
 */

import { jsonEqual } from "@/lib/domain/canvasDocument"
import { isRecord } from "@/lib/utils"

export type JsonValue = null | boolean | number | string | JsonValue[] | { [key: string]: JsonValue }
export type JsonObject = { [key: string]: JsonValue }

/** One nbformat cell. `source` and the text of outputs are one string or the file's list of lines. */
export interface NotebookCellContent {
  cell_type: string
  id?: string
  source: string | string[]
  metadata: JsonObject
  outputs?: JsonObject[]
  execution_count?: number | null
  attachments?: JsonObject
  [key: string]: JsonValue | undefined
}

export interface NotebookContent {
  cells: NotebookCellContent[]
  metadata: JsonObject
  nbformat: number
  nbformat_minor: number
}

/** The part of a `@jupyter/ydoc` cell the app uses. */
export interface SharedCellLike {
  /** Undefined for a cell loaded without one, as below nbformat 4.5. */
  readonly id: string | undefined
  readonly cell_type: string
  getSource(): string
  updateSource(start: number, end: number, value?: string): void
  setMetadata(key: string, value: JsonValue): void
  deleteMetadata(key: string): void
  /** Code cells only. */
  setOutputs?(outputs: unknown[]): void
  execution_count?: number | null
}

/** The part of a `@jupyter/ydoc` `YNotebook` the app uses. */
export interface SharedNotebookLike {
  readonly cells: readonly SharedCellLike[]
  readonly isDisposed?: boolean
  /** Its `update` sees every change, `YNotebook.changed` none of a cell's source, outputs or execution count. */
  readonly ydoc: {
    on(event: "update", listener: () => void): void
    off(event: "update", listener: () => void): void
  }
  insertCell(index: number, cell: NotebookCellContent): SharedCellLike
  /** Remove the cells `from` (inclusive) to `to` (exclusive). */
  deleteCellRange(from: number, to: number): void
  /** Move the cell at `from` so it ends at index `to`. */
  moveCell(from: number, to: number): void
  setMetadata(key: string, value: JsonValue): void
  deleteMetadata(key: string): void
  /** Bundle the changes of `f`. Not `undoable` ones stay out of the user's undo stack. */
  transact(f: () => void, undoable?: boolean): void
  /** The nbformat content, typed loosely because the library's metadata types are wider than JSON. */
  toJSON(): object
}

/** One change to a live notebook. In a list each `index` holds once the ops before it are applied, those of the structure come first. */
export type NotebookOp =
  | { type: "deleteCell"; index: number }
  | { type: "insertCell"; index: number; cell: NotebookCellContent }
  | { type: "moveCell"; from: number; to: number }
  | { type: "source"; index: number; value: string }
  | { type: "outputs"; index: number; outputs: JsonObject[] }
  | { type: "executionCount"; index: number; value: number | null }
  | { type: "cellMetadata"; index: number; set: JsonObject; remove: string[] }
  | { type: "notebookMetadata"; set: JsonObject; remove: string[] }

const isObject = isRecord<JsonValue>
const isString = (value: unknown): value is string => typeof value === "string"
const isLines = (value: unknown): value is string[] => Array.isArray(value) && value.every(isString)

/** Python's `str.splitlines(True)`, which nbformat writes multi-line text with. */
const LINE = /[^\n\r\v\f\x1c-\x1e\x85\u2028\u2029]*(?:\r\n|[\n\r\v\f\x1c-\x1e\x85\u2028\u2029])|[^\n\r\v\f\x1c-\x1e\x85\u2028\u2029]+/g

export function splitLines(text: string): string[] {
  return text.match(LINE) ?? []
}

/** nbformat writes these mimes as lines and keeps every other (base64, JSON) as it is. */
const isLineMime = (mime: string) => mime.startsWith("text/") || mime === "application/javascript" || mime === "image/svg+xml"

const EMPTY_NOTEBOOK = (): NotebookContent => ({ cells: [], metadata: {}, nbformat: 4, nbformat_minor: 5 })

/** Blank text is an empty notebook, anything else that is not a notebook throws. */
export function parseNotebook(text: string): NotebookContent {
  if (text.trim() === "") return EMPTY_NOTEBOOK()
  const parsed: unknown = JSON.parse(text)
  if (!isObject(parsed) || !Array.isArray(parsed.cells) || typeof parsed.nbformat !== "number" || !parsed.cells.every(isObject)) {
    throw new Error("Not a notebook")
  }
  if (!isObject(parsed.metadata)) parsed.metadata = {}
  if (typeof parsed.nbformat_minor !== "number") parsed.nbformat_minor = 0
  return parsed as unknown as NotebookContent
}

const joinLines = (value: JsonValue | undefined): JsonValue | undefined => (isLines(value) ? value.join("") : value)

function rejoinBundle(bundle: JsonValue | undefined): JsonValue | undefined {
  if (!isObject(bundle)) return bundle
  const out: JsonObject = {}
  for (const [mime, value] of Object.entries(bundle)) out[mime] = isLineMime(mime) ? (joinLines(value) as JsonValue) : value
  return out
}

function rejoinOutput(output: JsonObject): JsonObject {
  const out: JsonObject = { ...output }
  if ((output.output_type === "execute_result" || output.output_type === "display_data") && isObject(output.data)) out.data = rejoinBundle(output.data) as JsonObject
  else if (output.output_type && isLines(output.text)) out.text = output.text.join("")
  return out
}

/** A copy of the notebook with `source` and text outputs as strings. */
export function rejoinNotebook(content: NotebookContent): NotebookContent {
  const cells = content.cells.map((cell) => {
    const next: NotebookCellContent = { ...structuredClone(cell), source: joinLines(cell.source) as string }
    if (isObject(cell.attachments)) next.attachments = Object.fromEntries(Object.entries(cell.attachments).map(([name, bundle]) => [name, rejoinBundle(bundle) as JsonValue]))
    if (Array.isArray(cell.outputs)) next.outputs = cell.outputs.map((output) => rejoinOutput(structuredClone(output)))
    return next
  })
  return { ...content, cells, metadata: structuredClone(content.metadata) }
}

/** Cell metadata the notebook library adds. */
const CELL_UI_KEYS = ["trusted", "editable"]
/** Notebook metadata the library drops on load, which the file keeps. */
const NOTEBOOK_KEPT_KEYS = ["orig_nbformat", "orig_nbformat_minor"]

/** Finds the cell of `original` a cell came from, by id, else by position. */
function originalCellFinder(original: NotebookContent | undefined): (cell: NotebookCellContent, index: number) => NotebookCellContent | undefined {
  if (!original) return () => undefined
  const byId = new Map<string, NotebookCellContent>()
  for (const cell of original.cells) if (typeof cell.id === "string" && !byId.has(cell.id)) byId.set(cell.id, cell)
  return (cell, index) => {
    if (typeof cell.id === "string") {
      const found = byId.get(cell.id)
      if (found) return found
    }
    const positional = original.cells[index]
    if (positional && positional.cell_type === cell.cell_type && (positional.id === undefined || cell.id === undefined)) return positional
    return undefined
  }
}

/** `content` without what the notebook library added to the stored notebook `original`, and with what it dropped. */
function canonicalNotebook(content: NotebookContent, original: NotebookContent | undefined): NotebookContent {
  const rejoined = rejoinNotebook(content)
  const find = originalCellFinder(original)
  const noIds = rejoined.nbformat === 4 && rejoined.nbformat_minor < 5
  rejoined.cells = rejoined.cells.map((cell, index) => {
    const match = find(cell, index)
    if (noIds || (match && match.id === undefined)) delete cell.id
    const metadata: JsonObject = {}
    for (const [key, value] of Object.entries(cell.metadata ?? {})) {
      if (key === "trusted" || (key === "editable" && !(match && isObject(match.metadata) && "editable" in match.metadata))) continue
      metadata[key] = value
    }
    cell.metadata = metadata
    if (Array.isArray(cell.outputs)) cell.outputs = cell.outputs.map((output) => Object.fromEntries(Object.entries(output).filter(([key]) => key !== "transient")))
    return cell
  })
  if (original) {
    for (const key of NOTEBOOK_KEPT_KEYS) {
      if (!(key in rejoined.metadata) && key in original.metadata) rejoined.metadata[key] = structuredClone(original.metadata[key])
    }
  }
  return rejoined
}

const isSortedKeys = (keys: string[]) => keys.every((key, index) => index === 0 || keys[index - 1] < key)

/** `value` with its keys sorted, or in the order of `original` when that was not sorted. `child` overrides a key's value. */
function arranged(value: JsonValue | undefined, original: JsonValue | undefined, child?: (key: string) => JsonValue | undefined): JsonValue | undefined {
  if (Array.isArray(value)) return value.map((item, index) => arranged(item, Array.isArray(original) ? original[index] : undefined) as JsonValue)
  if (!isObject(value)) return value
  const source = isObject(original) ? original : undefined
  const originalKeys = source ? Object.keys(source) : []
  const keys = Object.keys(value)
  const order = !source || isSortedKeys(originalKeys)
    ? [...keys].sort()
    : [...originalKeys.filter((key) => key in value), ...keys.filter((key) => !(key in source)).sort()]
  const out: JsonObject = {}
  for (const key of order) {
    const override = child?.(key)
    out[key] = override !== undefined ? override : (arranged(value[key], source?.[key]) as JsonValue)
  }
  return out
}

/** `value` as `stored` writes it: in the same lines, as one string, else in new lines. */
function styledText(value: JsonValue | undefined, stored: JsonValue | undefined): JsonValue | undefined {
  if (!isString(value)) return value
  if (isLines(stored) && stored.join("") === value) return [...stored]
  if (isString(stored)) return value
  return splitLines(value)
}

function styledBundle(bundle: JsonValue | undefined, stored: JsonValue | undefined): JsonValue | undefined {
  if (!isObject(bundle)) return bundle
  const storedBundle = isObject(stored) ? stored : undefined
  const out: JsonObject = {}
  for (const [mime, value] of Object.entries(bundle)) out[mime] = (isLineMime(mime) ? styledText(value, storedBundle?.[mime]) : value) as JsonValue
  return out
}

function styledOutput(output: JsonObject, stored: JsonValue | undefined): JsonObject {
  const storedOutput = isObject(stored) && stored.output_type === output.output_type ? stored : undefined
  const out: JsonObject = { ...output }
  if (isObject(output.data)) out.data = styledBundle(output.data, storedOutput?.data) as JsonObject
  else if (output.output_type === "stream" && isString(output.text)) out.text = styledText(output.text, storedOutput?.text) as JsonValue
  return out
}

function styledCell(cell: NotebookCellContent, stored: NotebookCellContent | undefined): JsonObject {
  const out: JsonObject = { ...(cell as JsonObject), source: styledText(cell.source, stored?.source) as JsonValue }
  if (isObject(cell.attachments)) {
    out.attachments = Object.fromEntries(Object.entries(cell.attachments).map(([name, bundle]) => [name, styledBundle(bundle, isObject(stored?.attachments) ? stored.attachments[name] : undefined) as JsonValue]))
  }
  if (Array.isArray(cell.outputs)) out.outputs = cell.outputs.map((output, index) => styledOutput(output, stored?.outputs?.[index]))
  return out
}

/**
 * The file text of `content` in the format Jupyter writes. What equals `original`, the notebook as last stored, keeps its style,
 * so an unedited notebook round trips byte for byte.
 */
export function serializeNotebook(content: NotebookContent, original?: NotebookContent): string {
  const canonical = canonicalNotebook(content, original)
  const find = originalCellFinder(original)
  const cells = canonical.cells.map((cell, index) => {
    const stored = find(cell, index)
    return arranged(styledCell(cell, stored), stored as JsonObject | undefined) as JsonValue
  })
  const document = arranged(canonical as unknown as JsonObject, original as unknown as JsonObject | undefined, (key) => (key === "cells" ? cells : undefined))
  return `${JSON.stringify(document, null, 1)}\n`
}

/** A text of `content` for comparisons, equal for notebooks that hold the same data. */
export function normalizeNotebook(content: NotebookContent, original?: NotebookContent): string {
  return JSON.stringify(arranged(canonicalNotebook(content, original) as unknown as JsonObject, undefined))
}

const hasUniqueIds = (cells: NotebookCellContent[]) => {
  const seen = new Set<string>()
  for (const cell of cells) {
    if (typeof cell.id !== "string" || seen.has(cell.id)) return false
    seen.add(cell.id)
  }
  return true
}

function withoutId(cell: NotebookCellContent): NotebookCellContent {
  const copy = { ...cell }
  delete copy.id
  return copy
}

const isCode = (cell: NotebookCellContent) => cell.cell_type === "code"

function mergeableMetadata(metadata: JsonObject | undefined, ignored: readonly string[]): JsonObject {
  const out: JsonObject = {}
  for (const [key, value] of Object.entries(metadata ?? {})) if (!ignored.includes(key)) out[key] = value
  return out
}

/** Whether the file changed the value to one the editor does not have yet. */
const takesIncoming = (base: JsonValue | undefined, current: JsonValue | undefined, incoming: JsonValue | undefined) =>
  !jsonEqual(current, incoming) && !jsonEqual(base, incoming)

function metadataOps(base: JsonObject | undefined, current: JsonObject, incoming: JsonObject, ignored: readonly string[]): { set: JsonObject; remove: string[] } {
  const [b, c, i] = [mergeableMetadata(base, ignored), mergeableMetadata(current, ignored), mergeableMetadata(incoming, ignored)]
  const set: JsonObject = {}
  const remove: string[] = []
  for (const key of new Set([...Object.keys(c), ...Object.keys(i)])) {
    if (!takesIncoming(b[key], c[key], i[key])) continue
    if (i[key] === undefined) remove.push(key)
    else set[key] = structuredClone(i[key])
  }
  return { set, remove }
}

const sameCell = (a: NotebookCellContent, b: NotebookCellContent) =>
  a.cell_type === b.cell_type
  && jsonEqual(a.source, b.source)
  && jsonEqual(a.outputs, b.outputs)
  && jsonEqual(a.execution_count, b.execution_count)
  && jsonEqual(a.attachments, b.attachments)
  && jsonEqual(mergeableMetadata(a.metadata, CELL_UI_KEYS), mergeableMetadata(b.metadata, CELL_UI_KEYS))

/** A key per cell of each notebook, unique within it: cells with the same key are the same cell. */
export interface CellKeys {
  base: string[]
  current: string[]
  incoming: string[]
}

/** `diffMatchedNotebooks` with the cells matched by id, or by position when one of the notebooks lacks unique ids. */
export function diffNotebook(base: NotebookContent, current: NotebookContent, incoming: NotebookContent): NotebookOp[] {
  const isMatchedById = [base, current, incoming].every(({ cells }) => hasUniqueIds(cells))
  if (isMatchedById) {
    const idsOf = ({ cells }: NotebookContent) => cells.map((cell) => cell.id as string)
    return diffMatchedNotebooks(base, current, incoming, { base: idsOf(base), current: idsOf(current), incoming: idsOf(incoming) })
  }
  const positionsOf = ({ cells }: NotebookContent) => cells.map((_, index) => `${index}`)
  const keys = { base: positionsOf(base), current: positionsOf(current), incoming: positionsOf(incoming) }
  // Ids are missing or repeated here: the model gives an inserted cell its own
  return diffMatchedNotebooks(base, current, { ...incoming, cells: incoming.cells.map(withoutId) }, keys)
}

/**
 * The changes that merge the stored notebook `incoming` into the editor's `current`, both descended from `base`.
 *
 * A value both sides changed takes the one of `incoming`. Exceptions:
 * - A cell only the editor added stays, one only the editor deleted stays deleted unless `incoming` changed it
 * - The editor's cell order stays unless `incoming` moved a cell
 */
export function diffMatchedNotebooks(base: NotebookContent, current: NotebookContent, incoming: NotebookContent, keys: CellKeys): NotebookOp[] {
  const [b, c, inc] = [rejoinNotebook(base), rejoinNotebook(current), rejoinNotebook(incoming)]
  const { base: bKeys, current: cKeys, incoming: iKeys } = keys
  const bCells = new Map(bKeys.map((key, index) => [key, b.cells[index]]))
  const cCells = new Map(cKeys.map((key, index) => [key, c.cells[index]]))
  const iCells = new Map(iKeys.map((key, index) => [key, inc.cells[index]]))

  const removed = new Set<string>()
  // A model cannot change the type or attachments of a cell in place
  const replaced = new Set<string>()
  for (const key of cKeys) {
    const [was, now, next] = [bCells.get(key), cCells.get(key) as NotebookCellContent, iCells.get(key)]
    if (!next) {
      if (was) removed.add(key)
      continue
    }
    const typeChanged = now.cell_type !== next.cell_type && was?.cell_type !== next.cell_type
    const attachmentsChanged = takesIncoming(was?.attachments, now.attachments, next.attachments)
    if (typeChanged || attachmentsChanged) replaced.add(key)
  }
  const inserted = new Set<string>()
  for (const key of iKeys) {
    if (cCells.has(key)) continue
    const was = bCells.get(key)
    if (!was || !sameCell(was, iCells.get(key) as NotebookCellContent)) inserted.add(key)
  }

  const kept = cKeys.filter((key) => !removed.has(key))
  const baseOrder = bKeys.filter((key) => iCells.has(key))
  const incomingOrder = iKeys.filter((key) => bCells.has(key))
  const incomingMoved = baseOrder.some((key, index) => key !== incomingOrder[index])
  let target: string[]
  if (!incomingMoved) {
    target = [...kept]
    for (const key of iKeys) {
      if (!inserted.has(key)) continue
      let after = iKeys.indexOf(key) - 1
      while (after >= 0 && !target.includes(iKeys[after])) after--
      target.splice(after < 0 ? 0 : target.indexOf(iKeys[after]) + 1, 0, key)
    }
  } else {
    target = iKeys.filter((key) => inserted.has(key) || kept.includes(key))
    for (const key of kept) {
      if (iCells.has(key)) continue
      let before = cKeys.indexOf(key) - 1
      while (before >= 0 && !target.includes(cKeys[before])) before--
      target.splice(before < 0 ? 0 : target.indexOf(cKeys[before]) + 1, 0, key)
    }
  }

  const ops: NotebookOp[] = []
  const notebook = metadataOps(b.metadata, c.metadata, inc.metadata, NOTEBOOK_KEPT_KEYS)
  if (Object.keys(notebook.set).length || notebook.remove.length) ops.push({ type: "notebookMetadata", ...notebook })

  const order = [...cKeys]
  for (let index = order.length - 1; index >= 0; index--) {
    if (!removed.has(order[index]) && !replaced.has(order[index])) continue
    ops.push({ type: "deleteCell", index })
    order.splice(index, 1)
  }
  target.forEach((key, index) => {
    if (inserted.has(key) || replaced.has(key)) {
      ops.push({ type: "insertCell", index, cell: structuredClone(iCells.get(key) as NotebookCellContent) })
      order.splice(index, 0, key)
    } else if (order[index] !== key) {
      const from = order.indexOf(key, index)
      ops.push({ type: "moveCell", from, to: index })
      order.splice(index, 0, ...order.splice(from, 1))
    }
  })

  target.forEach((key, index) => {
    const [was, now, next] = [bCells.get(key), cCells.get(key), iCells.get(key)]
    if (inserted.has(key) || replaced.has(key) || !now || !next) return
    if (takesIncoming(was?.source, now.source, next.source)) ops.push({ type: "source", index, value: next.source as string })
    if (isCode(now) && isCode(next)) {
      if (takesIncoming(was?.outputs, now.outputs, next.outputs)) ops.push({ type: "outputs", index, outputs: structuredClone(next.outputs ?? []) })
      if (takesIncoming(was?.execution_count, now.execution_count, next.execution_count)) ops.push({ type: "executionCount", index, value: next.execution_count ?? null })
    }
    const metadata = metadataOps(was?.metadata, now.metadata, next.metadata, CELL_UI_KEYS)
    if (Object.keys(metadata.set).length || metadata.remove.length) ops.push({ type: "cellMetadata", index, ...metadata })
  })
  return ops
}

/** Replace the text of `cell`, touching only the span that differs so a cursor elsewhere in the cell stays put. */
export function setCellSource(cell: Pick<SharedCellLike, "getSource" | "updateSource">, value: string): void {
  const old = cell.getSource()
  if (old === value) return
  let start = 0
  const shortest = Math.min(old.length, value.length)
  while (start < shortest && old.charCodeAt(start) === value.charCodeAt(start)) start++
  let oldEnd = old.length
  let newEnd = value.length
  while (oldEnd > start && newEnd > start && old.charCodeAt(oldEnd - 1) === value.charCodeAt(newEnd - 1)) {
    oldEnd--
    newEnd--
  }
  // Never cut a surrogate pair in two
  const isHigh = (code: number) => code >= 0xd800 && code <= 0xdbff
  const isLow = (code: number) => code >= 0xdc00 && code <= 0xdfff
  if (start > 0 && isHigh(old.charCodeAt(start - 1))) start--
  if (oldEnd < old.length && isLow(old.charCodeAt(oldEnd))) {
    oldEnd++
    newEnd++
  }
  cell.updateSource(start, oldEnd, value.slice(start, newEnd))
}

function applyMetadata(target: Pick<SharedNotebookLike, "setMetadata" | "deleteMetadata">, set: JsonObject, remove: string[]): void {
  for (const [key, value] of Object.entries(set)) target.setMetadata(key, value)
  for (const key of remove) target.deleteMetadata(key)
}

/** Apply `ops` to `model`, outside the undo stack. */
export function applyNotebookOps(model: SharedNotebookLike, ops: readonly NotebookOp[]): void {
  // A `YNotebook` updates its `cells` list when a transaction ends, so each change of the structure needs its own
  const fields: NotebookOp[] = []
  for (const op of ops) {
    if (op.type === "deleteCell") model.transact(() => model.deleteCellRange(op.index, op.index + 1), false)
    else if (op.type === "insertCell") model.transact(() => { model.insertCell(op.index, op.cell) }, false)
    else if (op.type === "moveCell") model.transact(() => model.moveCell(op.from, op.to), false)
    else fields.push(op)
  }
  if (fields.length === 0) return
  model.transact(() => {
    for (const op of fields) {
      switch (op.type) {
        case "source":
          setCellSource(model.cells[op.index], op.value)
          break
        case "outputs":
          model.cells[op.index].setOutputs?.(op.outputs)
          break
        case "executionCount":
          model.cells[op.index].execution_count = op.value
          break
        case "cellMetadata":
          applyMetadata(model.cells[op.index], op.set, op.remove)
          break
        case "notebookMetadata":
          applyMetadata(model, op.set, op.remove)
          break
      }
    }
  }, false)
}

/** Merge the stored notebook `incoming` into `model`, whose last stored notebook was `base`. */
export function applyIncomingNotebook(model: SharedNotebookLike, base: NotebookContent, incoming: NotebookContent): void {
  applyNotebookOps(model, diffNotebook(base, notebookOf(model), incoming))
}

export function notebookOf(model: SharedNotebookLike): NotebookContent {
  return model.toJSON() as NotebookContent
}

export type IndexPair = [number, number]

/** Longest common subsequence of `a[aFrom, aTo)` and `b[bFrom, bTo)` as index pairs in order. */
export function longestCommonSubsequence<A, B>(a: A[], b: B[], [aFrom, aTo, bFrom, bTo]: number[], equal: (x: A, y: B) => boolean): IndexPair[] {
  const [n, m] = [aTo - aFrom, bTo - bFrom]
  const lengths = Array.from({ length: n + 1 }, () => new Array<number>(m + 1).fill(0))
  for (let i = n - 1; i >= 0; i--) {
    for (let j = m - 1; j >= 0; j--) {
      lengths[i][j] = equal(a[aFrom + i], b[bFrom + j]) ? lengths[i + 1][j + 1] + 1 : Math.max(lengths[i + 1][j], lengths[i][j + 1])
    }
  }
  const pairs: IndexPair[] = []
  for (let i = 0, j = 0; i < n && j < m;) {
    if (equal(a[aFrom + i], b[bFrom + j])) pairs.push([aFrom + i++, bFrom + j++])
    else if (lengths[i + 1][j] >= lengths[i][j + 1]) i++
    else j++
  }
  return pairs
}

/** The lines of `text` that `other` lacks, compared in order. */
function linesMissingIn(other: string, text: string): string[] {
  const [lines, otherLines] = [text.split("\n"), other.split("\n")]
  // Comparing all lines takes quadratic memory, and edits mostly leave both ends alone
  let start = 0
  while (start < lines.length && start < otherLines.length && lines[start] === otherLines[start]) start++
  let [end, otherEnd] = [lines.length, otherLines.length]
  while (end > start && otherEnd > start && lines[end - 1] === otherLines[otherEnd - 1]) {
    end--
    otherEnd--
  }
  const common = longestCommonSubsequence(lines, otherLines, [start, end, start, otherEnd], (a, b) => a === b)
  const shared = new Set(common.map(([index]) => index))
  return lines.slice(start, end).filter((_, offset) => !shared.has(start + offset))
}

const sourceOf = (cell: NotebookCellContent | undefined) => (joinLines(cell?.source) ?? "") as string

/**
 * The lines the user typed since `base` that `stored` lacks, one text per cell of `current` that has any.
 * Without unique ids in all three notebooks their cells are compared as one text, as an added cell shifts the positions.
 */
export function lostCellTexts(base: NotebookContent, current: NotebookContent, stored: NotebookContent): string[] {
  const lostOf = (was: string, now: string, kept: string) => {
    const missing = new Set(linesMissingIn(kept, now))
    return linesMissingIn(was, now).filter((line) => missing.has(line)).join("\n")
  }
  const isMatchedById = [base, current, stored].every(({ cells }) => hasUniqueIds(cells))
  if (!isMatchedById) {
    const wholeText = ({ cells }: NotebookContent) => cells.map(sourceOf).join("\n")
    return [lostOf(wholeText(base), wholeText(current), wholeText(stored))].filter((text) => text.trim() !== "")
  }
  const [baseCells, storedCells] = [base, stored].map(({ cells }) => new Map(cells.map((cell) => [cell.id, cell])))
  return current.cells
    .map((cell) => lostOf(sourceOf(baseCells.get(cell.id)), sourceOf(cell), sourceOf(storedCells.get(cell.id))))
    .filter((text) => text.trim() !== "")
}
