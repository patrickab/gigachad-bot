// Pure geometry of the phone's read-only architecture diagram: the camera that fits a view, and where connections run.
// - Positions are the view's own (`readArchitecture` applies the saved layout), in diagram px
// - A saved bend moves a connection's middle off the line between the box centres, along its normal: the desktop's
//   `bendPoint` of `lib/domain/edgeRouting` (whose libavoid router stays unloaded: the phone never routes)
import type { ArchitectureViewNode } from "@/lib/domain/architecture"
import { bendPoint, centre as centreOf, type Point, type Rect as Box } from "@/lib/domain/edgeRouting"

export type { Point }
/** Diagram px to screen px: `screen = diagram * scale + (x, y)`. */
export interface Camera { x: number; y: number; scale: number }

export const MIN_SCALE = 0.1
export const MAX_SCALE = 3
const FIT_PADDING_PX = 24
const FIT_MAX_SCALE = 1

export const clampScale = (scale: number) => Math.min(MAX_SCALE, Math.max(MIN_SCALE, scale))

/** The camera showing every node within a viewport of `width` x `height`, never enlarged past 100%. */
export function fitCamera(nodes: readonly ArchitectureViewNode[], width: number, height: number): Camera {
  if (nodes.length === 0) return { x: 0, y: 0, scale: FIT_MAX_SCALE }
  const left = Math.min(...nodes.map((node) => node.x))
  const top = Math.min(...nodes.map((node) => node.y))
  const right = Math.max(...nodes.map((node) => node.x + node.width))
  const bottom = Math.max(...nodes.map((node) => node.y + node.height))
  const availableWidth = Math.max(1, width - 2 * FIT_PADDING_PX)
  const availableHeight = Math.max(1, height - 2 * FIT_PADDING_PX)
  const scale = clampScale(Math.min(FIT_MAX_SCALE, availableWidth / (right - left), availableHeight / (bottom - top)))
  return {
    x: (width - (right - left) * scale) / 2 - left * scale,
    y: (height - (bottom - top) * scale) / 2 - top * scale,
    scale,
  }
}

/** Where the ray from `box`'s centre toward `toward` leaves the box. */
function borderPoint(box: Box, toward: Point): Point {
  const centre = centreOf(box)
  const dx = toward.x - centre.x
  const dy = toward.y - centre.y
  if (dx === 0 && dy === 0) return centre
  const reachX = dx === 0 ? Infinity : box.width / 2 / Math.abs(dx)
  const reachY = dy === 0 ? Infinity : box.height / 2 / Math.abs(dy)
  const reach = Math.min(reachX, reachY)
  return { x: centre.x + dx * reach, y: centre.y + dy * reach }
}

/** An SVG path from `source`'s border to `target`'s, through the bend point when `bend` is set, and where its label sits. */
export function connectionPath(source: Box, target: Box, bend: number | null): { path: string; labelAt: Point } {
  const middle = bendPoint(source, target, bend ?? 0)
  const start = borderPoint(source, middle)
  const end = borderPoint(target, middle)
  if (!bend) return { path: `M ${start.x} ${start.y} L ${end.x} ${end.y}`, labelAt: middle }
  // A quadratic curve passes its control point's halfway mark at t = 0.5, so this control makes it pass `middle`
  const control = { x: 2 * middle.x - (start.x + end.x) / 2, y: 2 * middle.y - (start.y + end.y) / 2 }
  return { path: `M ${start.x} ${start.y} Q ${control.x} ${control.y} ${end.x} ${end.y}`, labelAt: middle }
}
