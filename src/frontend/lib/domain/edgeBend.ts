// Geometry of a connection's bend: the point a bend passes through between two cards, and the bend that reaches a point.
// Kept out of edgeRouting.ts for the routing worker: a worker that imports the module starting it never ends `next build`

export interface Point { x: number, y: number }

export interface Rect extends Point {
  width: number
  height: number
}

export const centre = (rect: Rect): Point => ({ x: rect.x + rect.width / 2, y: rect.y + rect.height / 2 })

/** The point `offset` off the midpoint of `a` and `b`, along the normal of the line joining them. */
export function normalPoint(a: Point, b: Point, offset: number): Point {
  const length = Math.hypot(b.x - a.x, b.y - a.y) || 1
  return { x: (a.x + b.x) / 2 - (b.y - a.y) / length * offset, y: (a.y + b.y) / 2 + (b.x - a.x) / length * offset }
}

/** The offset that puts `normalPoint(a, b, offset)` level with `point`: its inverse. */
export function normalOffset(a: Point, b: Point, point: Point): number {
  const length = Math.hypot(b.x - a.x, b.y - a.y) || 1
  return (point.x - (a.x + b.x) / 2) * -(b.y - a.y) / length + (point.y - (a.y + b.y) / 2) * (b.x - a.x) / length
}

/** Where a connection with this bend passes. */
export const bendPoint = (source: Rect, target: Rect, bend: number): Point => normalPoint(centre(source), centre(target), bend)

/** The bend that makes a connection pass level with `point`. */
export const bendThrough = (source: Rect, target: Rect, point: Point): number => normalOffset(centre(source), centre(target), point)
