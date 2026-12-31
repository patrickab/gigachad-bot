// The canvas document: its entities and their mutations, reading saved canvases including legacy ones, diffing and undo.
// Entities are matched by their `id`.
import type { EdgeStyle } from "./edgeRouting"
import type { StrokeData } from "@/lib/drawing"

export const A4_WIDTH = 794
export const A4_ASPECT = 1123 / 794 // height / width
/** Height / width of an image or PDF until its real aspect is measured. */
export const FALLBACK_ASPECT = 1.3
/** Height / width of a nested canvas window. */
export const CANVAS_ASPECT = 0.7
export const TEXT_DEFAULT_WIDTH = 240
export const TEXT_DEFAULT_HEIGHT = 80

/** A page or image that is part of the artwork and so of the export. */
export interface CanvasFrame {
  id: string
  kind: "page" | "image"
  x: number
  y: number
  width: number
  path?: string // image source; pages have none
}

type AttachmentBase = {
  id: string
  x: number
  y: number
  width: number
  height?: number // only architecture and document windows own their height
  title?: string // user label, independent of the file name
}

export type PdfAttachment = AttachmentBase & {
  kind: "pdf"
  path: string
  page?: number // selected page
}

export type NestedCanvasAttachment = AttachmentBase & {
  kind: "canvas"
  path?: string // a canvas file; inline canvases have none
  canvas?: CanvasDocument // inline contents
}

export type ArchitectureAttachment = AttachmentBase & {
  kind: "architecture-graph"
  path: string
  edgeStyle?: EdgeStyle // how connections are drawn; LikeC4 has no such setting
}

export type DocumentAttachment = AttachmentBase & {
  kind: "document"
  path: string
}

/** A live window on a file or nested canvas, not part of the export. */
export type CanvasAttachment = PdfAttachment | NestedCanvasAttachment | ArchitectureAttachment | DocumentAttachment
export type AttachmentKind = CanvasAttachment["kind"]

export type AttachmentPatch = { path?: string; title?: string; page?: number; edgeStyle?: EdgeStyle; canvas?: CanvasDocument }

/** A note in a resizable box, part of the export. */
export interface CanvasText {
  id: string
  x: number
  y: number
  width: number
  height: number
  text: string
  color: string
  size: number
}

export type ShapeKind = "box" | "diamond" | "ellipse" | "sticky"
export type ShapeFill = "tint" | "hatch" | "none"
export const DIAGRAM_COLORS = ["grey", "teal", "green", "blue", "violet", "orange", "yellow", "red"] as const
export type DiagramColor = (typeof DIAGRAM_COLORS)[number]

/** Resizing makes a shape no smaller. */
export const MIN_SHAPE_WIDTH = 40
export const MIN_SHAPE_HEIGHT = 30

/** A labelled shape of a diagram, part of the export. */
export interface CanvasShape {
  id: string
  kind: ShapeKind
  x: number
  y: number
  width: number
  height: number
  text: string
  color: DiagramColor
  fill: ShapeFill
}

/** An arrow that stays attached to the shapes `from` and `to`. */
export interface CanvasConnection {
  id: string
  from: string
  to: string
  color: DiagramColor
  label?: string
  dashed?: boolean
}

export interface CanvasDocument {
  version: 1
  viewport?: { scale: number; centerX: number; centerY: number }
  frames: CanvasFrame[]
  strokes: StrokeData[]
  attachments: CanvasAttachment[]
  texts: CanvasText[]
  shapes: CanvasShape[]
  connections: CanvasConnection[]
}

type CanvasEntity = CanvasFrame | StrokeData | CanvasAttachment | CanvasText | CanvasShape | CanvasConnection

/** The document's entity arrays, in the order mutations are derived in. */
export const CANVAS_COLLECTIONS = ["strokes", "frames", "attachments", "texts", "shapes", "connections"] as const
export type CanvasCollection = (typeof CANVAS_COLLECTIONS)[number]

/** Singular entity name as the backend's mutation protocol spells it. */
type CanvasEntityKind = "stroke" | "frame" | "attachment" | "text" | "shape" | "connection"

export const KIND_COLLECTION: Record<CanvasEntityKind, CanvasCollection> = {
  stroke: "strokes",
  frame: "frames",
  attachment: "attachments",
  text: "texts",
  shape: "shapes",
  connection: "connections",
}

export const COLLECTION_KIND: Record<CanvasCollection, CanvasEntityKind> = {
  strokes: "stroke",
  frames: "frame",
  attachments: "attachment",
  texts: "text",
  shapes: "shape",
  connections: "connection",
}

/** One canvas change: upsert sets `value` on entity `id`, delete omits it. */
export interface CanvasMutation {
  mutationId: string
  kind: "upsert" | "delete"
  entity: CanvasEntityKind
  id: string
  value?: Record<string, unknown>
}

export interface CanvasAcceptedBatch {
  canvasKey: string
  revision: number
  mutations: CanvasMutation[]
}

export interface CanvasSnapshot {
  revision: number
  document: CanvasDocument
}

/** Copy of `document` with the upserts and deletes applied in order; unaffected collections stay the same arrays. */
export function applyCanvasMutations(document: CanvasDocument, mutations: CanvasMutation[]): CanvasDocument {
  const next = { ...document }
  for (const change of mutations) {
    const collection = KIND_COLLECTION[change.entity]
    const values = [...(next[collection] as { id: string }[])]
    const index = values.findIndex((value) => value.id === change.id)
    if (change.kind === "delete") {
      if (index !== -1) values.splice(index, 1)
    } else if (index === -1) {
      values.push({ ...change.value, id: change.id })
    } else {
      values[index] = { ...change.value, id: change.id }
    }
    ;(next as Record<CanvasCollection, unknown>)[collection] = values
  }
  return next
}

export function emptyCanvasDoc(): CanvasDocument {
  return { version: 1, frames: [], strokes: [], attachments: [], texts: [], shapes: [], connections: [] }
}

export function canvasEntityId(): string {
  return crypto.randomUUID()
}

/** What is drawn on a canvas and gets selected, erased and handed to another canvas together. */
export type CanvasDrawing = Pick<CanvasDocument, "strokes" | "shapes" | "connections">

/** The strokes and shapes in `ids`, with the connections that lead from one of these shapes to another. */
export function drawingOf({ strokes, shapes, connections }: CanvasDrawing, ids: ReadonlySet<string>): CanvasDrawing {
  return {
    strokes: strokes.filter(({ id }) => ids.has(id)),
    shapes: shapes.filter(({ id }) => ids.has(id)),
    connections: connections.filter(({ from, to }) => ids.has(from) && ids.has(to)),
  }
}

export function withDrawing(doc: CanvasDocument, { strokes, shapes, connections }: CanvasDrawing): CanvasDocument {
  return {
    ...doc,
    strokes: [...doc.strokes, ...strokes],
    shapes: [...doc.shapes, ...shapes],
    connections: [...doc.connections, ...connections],
  }
}

/** Removes the drawn entities in `ids`; a shape takes its connections with it. */
export function withoutDrawn(doc: CanvasDocument, ids: ReadonlySet<string>): CanvasDocument {
  return {
    ...doc,
    strokes: doc.strokes.filter(({ id }) => !ids.has(id)),
    shapes: doc.shapes.filter(({ id }) => !ids.has(id)),
    connections: doc.connections.filter(({ id, from, to }) => !ids.has(id) && !ids.has(from) && !ids.has(to)),
  }
}

/** What the earliest canvases held instead of frames and attachments; a canvas with one of them is refused. */
const UNSUPPORTED_COLLECTIONS = ["pages", "imageEmbeds", "pdfEmbeds"]
// Older stored notes have no width and height
type LegacyText = Omit<CanvasText, "width" | "height"> & { width?: number; height?: number }
// Older stored strokes have no id
type LegacyStroke = Omit<StrokeData, "id"> & { id?: string }
type LegacyDoc = {
  version: 1
  viewport?: CanvasDocument["viewport"]
  strokes?: LegacyStroke[]
  frames?: CanvasFrame[]
  attachments?: CanvasAttachment[]
  texts?: LegacyText[]
  shapes?: CanvasShape[]
  connections?: CanvasConnection[]
}

function migrateStrokes(strokes: LegacyStroke[] | undefined): StrokeData[] {
  return (strokes ?? []).map((stroke) => stroke.id ? stroke as StrokeData : { ...stroke, id: canvasEntityId() })
}

/** Copy of `value` without `key`; the type stays that of `value`. */
export function omitKey<T extends object>(value: T, key: string): T {
  return Object.fromEntries(Object.entries(value).filter(([entryKey]) => entryKey !== key)) as T
}

function migrateAttachment(attachment: CanvasAttachment): CanvasAttachment {
  return attachment.kind === "canvas" && attachment.canvas
    ? { ...attachment, canvas: migrate(attachment.canvas) }
    : attachment
}

function migrateTexts(texts: LegacyText[] | undefined): CanvasText[] {
  return (texts ?? []).map((t) => ({ ...t, width: t.width ?? TEXT_DEFAULT_WIDTH, height: t.height ?? TEXT_DEFAULT_HEIGHT }))
}

function isJsonObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value)
}

/** Refuses entity lists a save would drop or garble. */
function checkCollections(document: LegacyDoc): void {
  const unsupported = UNSUPPORTED_COLLECTIONS.find((name) => name in document)
  if (unsupported) throw new Error(`This canvas is stored in an old format that is no longer supported: it holds "${unsupported}"`)
  for (const name of CANVAS_COLLECTIONS) {
    const entities: unknown = document[name] ?? []
    if (!Array.isArray(entities) || !entities.every(isJsonObject)) throw new Error(`The ${name} of this canvas are not a list of objects`)
  }
}

// Unknown top-level fields stay, so a save never loses what a newer version stored
function migrate(d: LegacyDoc): CanvasDocument {
  checkCollections(d)
  return {
    ...d,
    frames: d.frames ?? [],
    strokes: migrateStrokes(d.strokes),
    attachments: (d.attachments ?? []).map(migrateAttachment),
    texts: migrateTexts(d.texts),
    shapes: d.shapes ?? [],
    connections: d.connections ?? [],
  }
}

/**
 * Reads a saved canvas, adding missing stroke ids and note sizes; blank text is a new, empty one. Throws for anything else
 * that is no version 1 canvas, and for one of the earliest shape.
 */
export function parseCanvasDoc(text: string): CanvasDocument {
  if (!text.trim()) return emptyCanvasDoc()
  let parsed: unknown
  try {
    parsed = JSON.parse(text)
  } catch (cause) {
    throw new Error("This canvas is not valid JSON", { cause })
  }
  if (!isJsonObject(parsed) || parsed.version !== 1) throw new Error("This canvas has an unsupported format or version")
  return migrate(parsed as LegacyDoc)
}

export function serializeCanvasDoc(doc: CanvasDocument): string {
  return JSON.stringify(doc)
}

interface EntityChange<T extends { id: string }> {
  id: string
  before: T | null
  after: T | null
  beforeIndex: number
  afterIndex: number
}

/** Whether two values are the same JSON. Key order does not count: the server returns stored entities with reordered keys. */
export function jsonEqual(a: unknown, b: unknown): boolean {
  if (a === b) return true // Not Object.is: -0 and 0 are the same JSON
  if (typeof a !== "object" || typeof b !== "object" || a === null || b === null) return false
  if (Array.isArray(a) || Array.isArray(b)) {
    return Array.isArray(a) && Array.isArray(b) && a.length === b.length && a.every((item, index) => jsonEqual(item, b[index]))
  }
  const left = a as Record<string, unknown>
  const right = b as Record<string, unknown>
  // A key holding undefined is no JSON, so it equals a missing one
  return [...new Set([...Object.keys(left), ...Object.keys(right)])].every((key) => jsonEqual(left[key], right[key]))
}

/**
 * The entities that differ between two lists, ignoring those `same` calls equal. Changed and new ones come first in
 * `after` order, deleted ones follow in `before` order.
 */
export function diffEntities<T extends { id: string }>(
  before: readonly T[],
  after: readonly T[],
  same: (a: T, b: T) => boolean = jsonEqual,
): EntityChange<T>[] {
  const previous = new Map(before.map((entity, index) => [entity.id, { entity, index }]))
  const changes: EntityChange<T>[] = []
  after.forEach((entity, afterIndex) => {
    const prior = previous.get(entity.id)
    previous.delete(entity.id)
    if (prior && (prior.entity === entity || same(prior.entity, entity))) return
    changes.push({ id: entity.id, before: prior?.entity ?? null, after: entity, beforeIndex: prior?.index ?? -1, afterIndex })
  })
  for (const [id, { entity, index }] of previous) {
    changes.push({ id, before: entity, after: null, beforeIndex: index, afterIndex: -1 })
  }
  return changes
}

interface CanvasHistoryChange extends EntityChange<CanvasEntity> {
  collection: CanvasCollection
}

// Turning an attachment's page is navigation, not an edit
function sameForHistory(collection: CanvasCollection, a: CanvasEntity | null, b: CanvasEntity | null): boolean {
  if (collection === "attachments" && a && b) {
    const withoutPageA = omitKey(a as CanvasAttachment, "page")
    const withoutPageB = omitKey(b as CanvasAttachment, "page")
    return jsonEqual(withoutPageA, withoutPageB)
  }
  return jsonEqual(a, b)
}

export function historyChanges(before: CanvasDocument, after: CanvasDocument): CanvasHistoryChange[] {
  return CANVAS_COLLECTIONS.flatMap((collection) => {
    const beforeItems: CanvasEntity[] = before[collection]
    const afterItems: CanvasEntity[] = after[collection]
    if (beforeItems === afterItems) return []
    return diffEntities(beforeItems, afterItems, (a, b) => sameForHistory(collection, a, b)).map((change) => ({ ...change, collection }))
  })
}

/**
 * Undoes or redoes a recorded delta on the live document. A change whose entity was edited since is skipped; removed
 * entities return at their recorded index.
 */
export function restoreHistory(doc: CanvasDocument, changes: CanvasHistoryChange[], direction: "undo" | "redo"): CanvasDocument {
  const undoing = direction === "undo"
  let restored: CanvasDocument | null = null
  for (const collection of CANVAS_COLLECTIONS) {
    const collectionChanges = changes.filter((change) => change.collection === collection)
    if (collectionChanges.length === 0) continue
    const changesById = new Map(collectionChanges.map((change) => [change.id, change]))
    const current: CanvasEntity[] = doc[collection]
    const items = current.flatMap((entity) => {
      const change = changesById.get(entity.id)
      if (!change) return [entity]
      const expected = undoing ? change.after : change.before
      const replacement = undoing ? change.before : change.after
      if (!sameForHistory(collection, entity, expected)) return [entity]
      if (!replacement) return []
      if (collection === "attachments") {
        const attachment = entity as CanvasAttachment
        const page = "page" in attachment ? attachment.page : undefined
        return [{ ...(replacement as CanvasAttachment), ...(page === undefined ? {} : { page }) }]
      }
      return [replacement]
    })
    const indexOf = (change: CanvasHistoryChange) => undoing ? change.beforeIndex : change.afterIndex
    for (const change of collectionChanges
      .filter((change) => (undoing ? change.after : change.before) === null)
      .sort((a, b) => indexOf(a) - indexOf(b))) {
      const replacement = undoing ? change.before : change.after
      if (!replacement || items.some((entity) => entity.id === change.id)) continue
      items.splice(Math.max(0, Math.min(indexOf(change), items.length)), 0, replacement)
    }
    if (items.length === current.length && items.every((entity, index) => entity === current[index])) continue
    restored = { ...(restored ?? doc), [collection]: items }
  }
  return restored ?? doc
}
