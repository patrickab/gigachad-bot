// Where a connection's saved bend lies between its two cards, and the reverse; edgeRouting.ts passes all of it on to the views.
// - Trap: apart from edgeRouting.ts because the routing worker needs it too. A worker that imports edgeRouting.ts would hold the
//   module that starts it, and `next build` never ends on that loop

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

/** Where a connection with this bend passes: off the midpoint between the card centres, along the normal of the line joining them. */
export const bendPoint = (source: Rect, target: Rect, bend: number): Point => normalPoint(centre(source), centre(target), bend)

/** The bend that makes a connection pass `point`'s projection onto the normal: the inverse of `bendPoint`. */
export const bendThrough = (source: Rect, target: Rect, point: Point): number => normalOffset(centre(source), centre(target), point)
