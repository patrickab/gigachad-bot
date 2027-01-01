// Geometry of a canvas diagram: where connections meet their shapes, the lines between them and which shape a point hits.
import type { CanvasConnection, CanvasShape } from "./canvasDocument"
import { centre, type Point, type Rect } from "./edgeBend"
import { polylineMidpoint, roundedPath, type Side } from "./edgeRouting"

/** How diagrams are drawn: with hand-traced outlines and handwriting, or exact. */
export type DiagramLook = "sketch" | "clean"

/** Canvases are always hand-drawn, graphs let the user choose. */
export const CANVAS_LOOK: DiagramLook = "sketch"

interface ConnectionEnd extends Point { side: Side }
interface ConnectionEnds { start: ConnectionEnd; end: ConnectionEnd }

/** A drawn connection: its SVG path, where its label sits and where its arrow head points. */
export interface ConnectionLine {
  path: string
  /** Points along the line as [x, y], joined by straight segments. */
  points: number[][]
  labelPoint: Point
  tip: Point
  /** A point the arrow head points away from, straight outside the side it enters. */
  behindTip: Point
}

const END_GAP = 5 // between a shape's border and the line, less between shapes close together
const ALIGNED_WITHIN = 12 // ends this close to one axis are joined by a straight line
const ELBOW_RADIUS = 10

const OUTWARD: Record<Side, Point> = { left: { x: -1, y: 0 }, right: { x: 1, y: 0 }, top: { x: 0, y: -1 }, bottom: { x: 0, y: 1 } }

const isHorizontal = (side: Side) => side === "left" || side === "right"
const between = (a: Point, b: Point): Point => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 })

/** The sides of `from` and `to` that face each other across the wider gap. */
export function facingSides(from: Rect, to: Rect): [Side, Side] {
  const start = centre(from)
  const end = centre(to)
  const horizontalGap = Math.abs(end.x - start.x) - (from.width + to.width) / 2
  const verticalGap = Math.abs(end.y - start.y) - (from.height + to.height) / 2
  if (horizontalGap > verticalGap) return end.x > start.x ? ["right", "left"] : ["left", "right"]
  return end.y > start.y ? ["bottom", "top"] : ["top", "bottom"]
}

/** The point on `side` of `box`, `share` of the way along it. */
export function sidePoint(box: Rect, side: Side, share: number, gap: number): Point {
  switch (side) {
    case "left": return { x: box.x - gap, y: box.y + box.height * share }
    case "right": return { x: box.x + box.width + gap, y: box.y + box.height * share }
    case "top": return { x: box.x + box.width * share, y: box.y - gap }
    case "bottom": return { x: box.x + box.width * share, y: box.y + box.height + gap }
  }
}

/** How far `other` lies beyond `side` of `box`, negative when they overlap. */
function gapBeyond(box: Rect, side: Side, other: Rect): number {
  switch (side) {
    case "left": return box.x - other.x - other.width
    case "right": return other.x - box.x - box.width
    case "top": return box.y - other.y - other.height
    case "bottom": return other.y - box.y - box.height
  }
}

/** Where every connection meets its shapes. Several on one side share it evenly, in the order of the shapes they lead to. */
export function connectionEnds(shapes: readonly CanvasShape[], connections: readonly CanvasConnection[]): Map<string, ConnectionEnds> {
  const shapesById = new Map(shapes.map((shape) => [shape.id, shape]))
  const ends = new Map<string, ConnectionEnds>()
  const sideUsers = new Map<string, { shape: CanvasShape; other: CanvasShape; end: ConnectionEnd }[]>()
  const attach = (shape: CanvasShape, other: CanvasShape, side: Side): ConnectionEnd => {
    const end = { x: 0, y: 0, side }
    const key = `${shape.id}:${side}`
    sideUsers.set(key, [...(sideUsers.get(key) ?? []), { shape, other, end }])
    return end
  }

  for (const { id, from, to } of connections) {
    const source = shapesById.get(from)
    const target = shapesById.get(to)
    if (!source || !target || source === target) continue
    const [startSide, endSide] = facingSides(source, target)
    ends.set(id, { start: attach(source, target, startSide), end: attach(target, source, endSide) })
  }

  for (const users of sideUsers.values()) {
    const along = isHorizontal(users[0]!.end.side) ? "y" : "x"
    users.sort((a, b) => centre(a.other)[along] - centre(b.other)[along])
    users.forEach(({ shape, other, end }, index) => {
      const hasPointedSides = shape.kind === "diamond" || shape.kind === "ellipse"
      const share = hasPointedSides ? 0.5 : (index + 1) / (users.length + 1)
      const gap = Math.max(0, Math.min(END_GAP, gapBeyond(shape, end.side, other) / 2))
      Object.assign(end, sidePoint(shape, end.side, share, gap))
    })
  }
  return ends
}

/** A line in right angles, straight between ends that lie on one axis. */
export function connectionLine({ start, end }: ConnectionEnds): ConnectionLine {
  const across = isHorizontal(start.side) ? "y" : "x"
  const isStraight = Math.abs(start[across] - end[across]) < ALIGNED_WITHIN
  const middle = between(start, end)
  const corners: Point[] = isStraight
    ? [{ ...start, [across]: end[across] }, end]
    : isHorizontal(start.side)
      ? [start, { x: middle.x, y: start.y }, { x: middle.x, y: end.y }, end]
      : [start, { x: start.x, y: middle.y }, { x: end.x, y: middle.y }, end]
  const outward = OUTWARD[end.side]
  return {
    path: roundedPath(corners, ELBOW_RADIUS),
    points: corners.map(({ x, y }) => [x, y]),
    labelPoint: polylineMidpoint(corners),
    tip: end,
    behindTip: { x: end.x + outward.x, y: end.y + outward.y },
  }
}

/** Whether what lies under the shape shows through it and can be pressed there. */
export const isSeeThrough = ({ kind, fill }: CanvasShape): boolean => fill === "none" && kind !== "sticky"

/** The topmost shape under a point, `margin` around it included; a see-through one yields to a smaller shape it surrounds. */
export function shapeAt(shapes: readonly CanvasShape[], { x, y }: Point, margin = 0): CanvasShape | undefined {
  const isHit = (shape: CanvasShape) =>
    x >= shape.x - margin && x <= shape.x + shape.width + margin && y >= shape.y - margin && y <= shape.y + shape.height + margin
  const areaOf = ({ width, height }: CanvasShape) => width * height

  const fromTop = shapes.filter(isHit).reverse()
  const topmostFilled = fromTop.findIndex((shape) => !isSeeThrough(shape))
  const visible = topmostFilled === -1 ? fromTop : fromTop.slice(0, topmostFilled + 1)
  return visible.reduce<CanvasShape | undefined>((smallest, shape) => smallest && areaOf(smallest) <= areaOf(shape) ? smallest : shape, undefined)
}
