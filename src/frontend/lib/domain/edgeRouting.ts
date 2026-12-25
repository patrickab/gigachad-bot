// Geometry of the connections between cards, and the door to their routing.
// - Routing runs in web workers (edgeRoutingWorker.ts, the only module that
//   imports libavoid), since a dense diagram takes seconds. Without a worker or
//   the library every request answers null and connections stay unrouted
// - Geometry: attach slots on card sides, elbows, bends, rounded paths, and what
//   is drawn until a route arrives: a route stretched after its cards, or for a
//   left-to-right diagram one stepped around the cards
import { appPath } from "@/lib/paths"
import { centre, type Point, type Rect } from "./edgeBend"
import type { RoutingAnswer, RoutingRequest } from "./edgeRoutingWorker"

export { bendPoint, bendThrough, centre, normalOffset, normalPoint, type Point, type Rect } from "./edgeBend"

/** How connections are drawn: a preference of the window or canvas hosting the graph. */
export type EdgeStyle = "curved" | "elbow"

export type Side = "top" | "right" | "bottom" | "left"

export interface RouteCard extends Rect {
  id: string
  parent: string | null
  /** Frames other cards; connections pass its border freely and never attach to it by pin. */
  compound: boolean
}

export interface RouteEdge {
  id: string
  source: string
  target: string
  /** Offset of a via point from the midpoint between the two cards' centres, along the normal of the line joining them; 0 routes freely. */
  bend: number
  /** Where the connection meets a frame endpoint; a plain card picks its own side. */
  sourcePoint?: Point
  targetPoint?: Point
}

export interface RoutingStyle {
  /** "any": each end takes the card side libavoid finds cheapest. "rightward": every connection leaves a right side and enters a left one. */
  sides: "any" | "rightward"
  /** Clearance kept around cards. */
  clearance: number
  /** Gap between parallel stretches of different connections. */
  nudgeGap: number
}

/** Of a left-to-right diagram with narrow gaps between its columns; its layout sizes those gaps by these. */
export const RIGHTWARD_ROUTING: RoutingStyle = { sides: "rightward", clearance: 10, nudgeGap: 6 }

/** What to route: every connection around every card, all in one go. */
export interface RouteInput {
  cards: readonly RouteCard[]
  edges: readonly RouteEdge[]
  style?: RoutingStyle
}

/** Routes by connection id; a connection that cannot be routed is missing. */
export type Routes = ReadonlyMap<string, Point[]>

/** "settled" routes whole diagrams, "quick" the few connections a drag moves, which must not wait behind a whole diagram. */
export type RouterName = "settled" | "quick"

type RouteRequester = (input: RouteInput) => Promise<Routes | null>

const routers = new Map<RouterName, RouteRequester>()

/** Routes in the background, in the order asked; null when routing is unavailable or failed. A router's worker starts with its first request. */
export function requestRoutes(name: RouterName, input: RouteInput): Promise<Routes | null> {
  const router = routers.get(name) ?? startRouter()
  routers.set(name, router)
  return router(input)
}

let loading: Promise<boolean> | null = null

/** Starts the settled router once; resolves false if it cannot route, leaving connections unrouted. */
export function loadRouter(): Promise<boolean> {
  loading ??= requestRoutes("settled", { cards: [], edges: [] }).then((routes) => routes !== null)
  return loading
}

function startRouter(): RouteRequester {
  const waiting = new Map<number, (routes: Routes | null) => void>()
  let isBroken = false
  const giveUp = (cause: unknown) => {
    console.error("Connection routing is unavailable; connections are drawn without avoiding cards.", cause)
    isBroken = true
    for (const resolve of waiting.values()) resolve(null)
    waiting.clear()
  }

  let worker: Worker
  try {
    worker = new Worker(new URL("./edgeRoutingWorker.ts", import.meta.url), { type: "module" })
  } catch (error) {
    giveUp(error)
    return () => Promise.resolve(null)
  }
  worker.onerror = (event) => giveUp(event.message)
  worker.onmessage = ({ data }: MessageEvent<RoutingAnswer>) => {
    waiting.get(data.id)?.(data.routes)
    waiting.delete(data.id)
  }

  // Absolute: a worker may run from a blob URL, against which a path does not resolve
  const wasmUrl = new URL(appPath("/libavoid.wasm"), window.location.href).href
  let requestCount = 0
  return (input) => new Promise((resolve) => {
    if (isBroken) return resolve(null)
    const id = requestCount++
    waiting.set(id, resolve)
    worker.postMessage({ id, wasmUrl, input } satisfies RoutingRequest)
  })
}

/** Where `point` of a card at `before` lies once that card is at `after`. */
const carriedAlong = (point: Point, before: Rect, after: Rect): Point => ({
  x: after.x + (point.x - before.x) / before.width * after.width,
  y: after.y + (point.y - before.y) / before.height * after.height,
})

/** Two cards a route joins. */
export interface RouteEnds { source: Rect, target: Rect }

/** A right-angled route whose cards moved: its ends stay attached and its segments right-angled, cards in the way are ignored. */
export function stretchedRoute(route: Point[], before: RouteEnds, after: RouteEnds): Point[] {
  const [first, last] = [route[0], route[route.length - 1]]
  const from = carriedAlong(first, before.source, after.source)
  const to = carriedAlong(last, before.target, after.target)
  const shift = { x: from.x - first.x, y: from.y - first.y }
  const isMovedAsWhole = Math.abs(to.x - last.x - shift.x) < 0.01 && Math.abs(to.y - last.y - shift.y) < 0.01
  if (isMovedAsWhole) return route.map(({ x, y }) => ({ x: x + shift.x, y: y + shift.y }))

  const isHorizontal = (a: Point, b: Point) => Math.abs(a.x - b.x) >= Math.abs(a.y - b.y)
  if (route.length === 2) {
    // A straight line steps halfway once its ends are no longer level
    const middle = { x: (from.x + to.x) / 2, y: (from.y + to.y) / 2 }
    return isHorizontal(first, last)
      ? [from, { x: middle.x, y: from.y }, { x: middle.x, y: to.y }, to]
      : [from, { x: from.x, y: middle.y }, { x: to.x, y: middle.y }, to]
  }
  const corners = route.slice(1, -1).map((corner) => ({ ...corner }))
  if (isHorizontal(first, route[1])) corners[0].y = from.y
  else corners[0].x = from.x
  const lastCorner = corners[corners.length - 1]
  if (isHorizontal(route[route.length - 2], last)) lastCorner.y = to.y
  else lastCorner.x = to.x
  return [from, ...corners, to]
}

/** Whether no segment of a right-angled route runs through a card. */
export function isClearOfCards(route: readonly Point[], cards: readonly Rect[]): boolean {
  // Routes may touch a card's border, where they start and end
  const touch = 0.5
  return route.slice(1).every((to, index) => {
    const from = route[index]
    return cards.every((card) =>
      Math.max(from.x, to.x) <= card.x + touch || Math.min(from.x, to.x) >= card.x + card.width - touch
      || Math.max(from.y, to.y) <= card.y + touch || Math.min(from.y, to.y) >= card.y + card.height - touch)
  })
}

/** How far from a card a stepped route turns. */
const STEP_APPROACH = 12

interface CardColumn { left: number, right: number, cards: Rect[] }

/** Cards whose horizontal extents overlap, from left to right. */
function cardColumns(cards: readonly Rect[]): CardColumn[] {
  const columns: CardColumn[] = []
  for (const card of cards.toSorted((a, b) => a.x - b.x)) {
    const column = columns.at(-1)
    if (column && card.x < column.right) {
      column.right = Math.max(column.right, card.x + card.width)
      column.cards.push(card)
    } else columns.push({ left: card.x, right: card.x + card.width, cards: [card] })
  }
  return columns
}

/** The height nearest to `y` at which a line passes all of a column's cards. */
function passingHeight(y: number, { cards }: CardColumn): number {
  const isBlocked = (height: number) =>
    cards.some((card) => height > card.y - STEP_APPROACH / 2 && height < card.y + card.height + STEP_APPROACH / 2)
  if (!isBlocked(y)) return y
  const besideCards = cards.flatMap((card) => [card.y - STEP_APPROACH, card.y + card.height + STEP_APPROACH])
  return besideCards.filter((height) => !isBlocked(height)).sort((a, b) => Math.abs(a - y) - Math.abs(b - y))[0]
}

/**
 * A right-angled route from the right side of `source` to the left side of `target` that steps past the columns in between.
 *
 * Routes to one target share their last turn and stretch. `cards` are all of the diagram's, `source` and `target` among them.
 */
export function steppedRoute(source: Rect, target: Rect, cards: readonly Rect[]): Point[] {
  const columns = cardColumns(cards)
  const columnOf = (card: Rect) => columns.findIndex((column) => column.left <= card.x && card.x < column.right)
  const [sourceColumn, targetColumn] = [columnOf(source), columnOf(target)]
  const end = { x: target.x, y: centre(target).y }
  let y = centre(source).y
  const route: Point[] = [{ x: source.x + source.width, y }]
  const stepTo = (height: number, x: number) => {
    if (height !== y) route.push({ x, y }, { x, y: height })
    y = height
  }
  for (let index = sourceColumn + 1; index < targetColumn; index++) {
    stepTo(passingHeight(y, columns[index]), columns[index - 1].right + STEP_APPROACH)
  }
  stepTo(end.y, columns[targetColumn].left - STEP_APPROACH)
  return [...route, end]
}

// Soft avoidance: connections sharing a card side get their own slot on it
// instead of all leaving from the midpoint, so their paths run in separate
// lanes. Lines may still cross. This is the fallback before libavoid loads.
const SIDE_SPREAD = 0.68

interface AttachPoint extends Point {
  position: Side
}

export interface EdgeAttachment {
  source: AttachPoint
  target: AttachPoint
}

/** The point `ratio` (0 to 1) along `side` of `rect`. */
function slotPoint({ x, y, width, height }: Rect, side: Side, ratio: number): AttachPoint {
  if (side === "top") return { x: x + width * ratio, y, position: side }
  if (side === "bottom") return { x: x + width * ratio, y: y + height, position: side }
  if (side === "left") return { x, y: y + height * ratio, position: side }
  return { x: x + width, y: y + height * ratio, position: side }
}

function sideToward(rect: Rect, toward: Rect): Side {
  const from = centre(rect)
  const to = centre(toward)
  const dx = to.x - from.x
  const dy = to.y - from.y
  // Compare against the card's own aspect so wide cards still prefer left/right.
  if (Math.abs(dx) * rect.height > Math.abs(dy) * rect.width) return dx > 0 ? "right" : "left"
  return dy > 0 ? "bottom" : "top"
}

/**
 * Slot points for every edge, keyed by edge id. An edge with an endpoint
 * missing from `cards` is omitted.
 */
export function edgeAttachments(cards: readonly RouteCard[], edges: ReadonlyArray<Pick<RouteEdge, "id" | "source" | "target">>): Map<string, EdgeAttachment> {
  const byId = new Map(cards.map((card) => [card.id, card]))
  const ends = edges.flatMap((edge) => {
    const source = byId.get(edge.source)
    const target = byId.get(edge.target)
    if (!source || !target) return []
    return [
      { edgeId: edge.id, role: "source" as const, nodeId: edge.source, rect: source, side: sideToward(source, target), toward: target },
      { edgeId: edge.id, role: "target" as const, nodeId: edge.target, rect: target, side: sideToward(target, source), toward: source },
    ]
  })
  const groups = new Map<string, typeof ends>()
  for (const end of ends) {
    const key = `${end.nodeId}:${end.side}`
    groups.set(key, [...(groups.get(key) ?? []), end])
  }
  const points = new Map<string, AttachPoint>()
  for (const group of groups.values()) {
    // Order along the side by where the other card sits, so neighbouring lines
    // keep their relative order and do not cross just to reach their slot.
    const axis = group[0].side === "top" || group[0].side === "bottom" ? "x" : "y"
    const sorted = [...group].sort((a, b) => centre(a.toward)[axis] - centre(b.toward)[axis])
    sorted.forEach((end, index) => {
      const share = (index + 1) / (sorted.length + 1)
      const ratio = 0.5 + (share - 0.5) * SIDE_SPREAD
      points.set(`${end.edgeId}:${end.role}`, slotPoint(end.rect, end.side, ratio))
    })
  }
  return new Map(edges.flatMap((edge) => {
    const source = points.get(`${edge.id}:source`)
    const target = points.get(`${edge.id}:target`)
    return source && target ? [[edge.id, { source, target }] as const] : []
  }))
}

/** A polyline with each corner rounded off by up to `radius`, never more than half of either adjoining segment. */
export function roundedPath(points: readonly Point[], radius: number): string {
  let d = `M ${points[0].x} ${points[0].y}`
  for (let index = 1; index < points.length - 1; index += 1) {
    const prev = points[index - 1]
    const corner = points[index]
    const next = points[index + 1]
    const before = Math.hypot(corner.x - prev.x, corner.y - prev.y)
    const after = Math.hypot(next.x - corner.x, next.y - corner.y)
    if (before < 0.01 || after < 0.01) continue
    const cut = Math.min(radius, before / 2, after / 2)
    d += ` L ${corner.x - (corner.x - prev.x) / before * cut} ${corner.y - (corner.y - prev.y) / before * cut}`
      + ` Q ${corner.x} ${corner.y} ${corner.x + (next.x - corner.x) / after * cut} ${corner.y + (next.y - corner.y) / after * cut}`
  }
  const last = points[points.length - 1]
  return `${d} L ${last.x} ${last.y}`
}

/** The point halfway along a polyline. */
export function polylineMidpoint(points: readonly Point[]): Point {
  const lengths = points.slice(1).map((point, index) => Math.hypot(point.x - points[index].x, point.y - points[index].y))
  let left = lengths.reduce((sum, length) => sum + length, 0) / 2
  for (const [index, length] of lengths.entries()) {
    if (left <= length && length > 0) {
      const from = points[index]
      const to = points[index + 1]
      return { x: from.x + (to.x - from.x) * left / length, y: from.y + (to.y - from.y) * left / length }
    }
    left -= length
  }
  return points[0]
}

/** Arrowhead at `tip`, pointing away from `from`: 10px wings spread 0.4 rad either side. */
export function arrowHeadPath(tip: Point, from: Point): string {
  const angle = Math.atan2(tip.y - from.y, tip.x - from.x)
  const size = 10
  const wing = 0.4
  const left = { x: tip.x - Math.cos(angle - wing) * size, y: tip.y - Math.sin(angle - wing) * size }
  const right = { x: tip.x - Math.cos(angle + wing) * size, y: tip.y - Math.sin(angle + wing) * size }
  return `M ${left.x} ${left.y} L ${tip.x} ${tip.y} L ${right.x} ${right.y} Z`
}

// Orthogonal connector, like a flowchart: leave each card perpendicular to its
// side. Facing sides give a Z whose middle lane `bend` shifts along the axis;
// perpendicular sides give a single L. Corners are rounded.
export const CORNER_RADIUS = 8

/** The unrouted elbow between two attach points; `axis` is the way a Z's middle lane slides, null for an L. */
export function orthogonalRoute(from: AttachPoint, to: AttachPoint, bend: number) {
  const horizontal = (side: Side) => side === "left" || side === "right"
  let axis: "x" | "y" | null = null
  let raw: Point[]
  if (horizontal(from.position) && horizontal(to.position)) {
    const lane = (from.x + to.x) / 2 + bend
    raw = [from, { x: lane, y: from.y }, { x: lane, y: to.y }, to]
    axis = "x"
  } else if (!horizontal(from.position) && !horizontal(to.position)) {
    const lane = (from.y + to.y) / 2 + bend
    raw = [from, { x: from.x, y: lane }, { x: to.x, y: lane }, to]
    axis = "y"
  } else {
    raw = [from, horizontal(from.position) ? { x: to.x, y: from.y } : { x: from.x, y: to.y }, to]
  }
  const points = raw.filter((point, index) => index === 0 || Math.hypot(point.x - raw[index - 1].x, point.y - raw[index - 1].y) > 0.01)
  // The lane is only draggable on a Z; the handle rides its middle segment.
  const draggable = axis !== null && points.length === 4
  const handle = draggable ? { x: (points[1].x + points[2].x) / 2, y: (points[1].y + points[2].y) / 2 } : null
  return { points, d: roundedPath(points, CORNER_RADIUS), axis: draggable ? axis : null, handle }
}
