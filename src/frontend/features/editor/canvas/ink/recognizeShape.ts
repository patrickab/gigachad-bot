// Tells which shape a hand-drawn outline stands for.
import { DIAGRAM_COLORS_ON_WHITE } from "@/lib/diagramDrawing"
import { DIAGRAM_COLORS, type DiagramColor, type ShapeKind } from "@/lib/domain/canvasDocument"
import type { Rect } from "@/lib/domain/edgeRouting"
import { DEFAULT_PEN_COLOR, pointsBounds } from "@/lib/drawing"

const MIN_SIZE = 30 // canvas units; smaller loops are letters
const MAX_OPEN_SHARE = 0.16 // of the outline's length, between its two ends
// Share of its bounding box an outline fills: a box 1, an ellipse 0.79, a diamond 0.5
const MIN_BOX_FILL = 0.87
const MIN_ELLIPSE_FILL = 0.64
const MIN_DIAMOND_FILL = 0.38

function outlineLength(points: number[][]): number {
  return points.slice(1).reduce((length, [x, y], index) => length + Math.hypot(x! - points[index]![0]!, y! - points[index]![1]!), 0)
}

function enclosedArea(points: number[][]): number {
  const doubled = points.reduce((sum, [x, y], index) => {
    const [nextX, nextY] = points[(index + 1) % points.length]!
    return sum + x! * nextY! - nextX! * y!
  }, 0)
  return Math.abs(doubled) / 2
}

/** Null for a stroke that is open, small or no simple outline. */
export function recognizeShape(points: number[][]): { kind: ShapeKind; box: Rect } | null {
  const bounds = pointsBounds(points)
  if (!bounds) return null
  const box = { x: bounds.minX, y: bounds.minY, width: bounds.maxX - bounds.minX, height: bounds.maxY - bounds.minY }
  if (box.width < MIN_SIZE || box.height < MIN_SIZE) return null

  const [first, last] = [points[0]!, points.at(-1)!]
  const opening = Math.hypot(last[0]! - first[0]!, last[1]! - first[1]!)
  if (opening > outlineLength(points) * MAX_OPEN_SHARE) return null

  const fill = enclosedArea(points) / (box.width * box.height)
  if (fill >= MIN_BOX_FILL) return { kind: "box", box }
  if (fill >= MIN_ELLIPSE_FILL) return { kind: "ellipse", box }
  return fill >= MIN_DIAMOND_FILL ? { kind: "diamond", box } : null
}

const channels = (hex: string) => [1, 3, 5].map((start) => parseInt(hex.slice(start, start + 2), 16))

/** The diagram colour closest to a pen's; the default pen draws grey shapes. */
export function diagramColorOf(penColor: string): DiagramColor {
  if (penColor === DEFAULT_PEN_COLOR) return "grey"
  const pen = channels(penColor)
  const distanceTo = (color: DiagramColor) => Math.hypot(...channels(DIAGRAM_COLORS_ON_WHITE[color]).map((channel, index) => channel - pen[index]!))
  return DIAGRAM_COLORS.reduce((closest, color) => distanceTo(color) < distanceTo(closest) ? color : closest)
}
