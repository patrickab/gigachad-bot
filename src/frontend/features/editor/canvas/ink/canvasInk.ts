// Ink rules: pen and highlighter presets, building strokes from pointer samples, which pointer draws or erases, and erasing.
import { canvasEntityId, type CanvasShape } from "@/lib/domain/canvasDocument"
import type { ConnectionLine } from "@/lib/domain/diagramGeometry"
import { outlinePoints } from "@/lib/diagramDrawing"
import { inkPoint, penPressure, pointsBounds, type Bounds, type StrokeData } from "@/lib/drawing"

export const PRESET_COLORS = [
  { name: "Black", value: "#000000" },
  { name: "Red", value: "#dc2626" },
  { name: "Green", value: "#16a34a" },
  { name: "Blue", value: "#2563eb" },
] as const

/** The first is the default. */
export const HIGHLIGHT_COLORS = [
  { name: "Green", value: "#4ade80" },
  { name: "Yellow", value: "#facc15" },
  { name: "Pink", value: "#f472b6" },
  { name: "Blue", value: "#60a5fa" },
] as const

/** With none selected a stylus still writes, the mouse does not ink. */
const INK_TOOLS = ["pen", "highlighter", "eraser"] as const

export type InkTool = (typeof INK_TOOLS)[number]

export function isInkTool(tool: string | null): tool is InkTool {
  return INK_TOOLS.some((inkTool) => inkTool === tool)
}

export type StrokeSize = "thin" | "medium" | "thick"
const STROKE_WIDTHS: Record<StrokeSize, number> = { thin: 2, medium: 5, thick: 10 }
const HIGHLIGHT_WIDTHS: Record<StrokeSize, number> = { thin: 10, medium: 16, thick: 24 }

export function strokeWidth(size: StrokeSize, highlight: boolean): number {
  return highlight ? HIGHLIGHT_WIDTHS[size] : STROKE_WIDTHS[size]
}

export const ERASER_RADIUS_PX = 15

/** Appends unless the pen has not moved since the last point. */
export function appendStrokePoint(points: number[][], point: number[]): void {
  const last = points[points.length - 1]
  if (last?.[0] === point[0] && last[1] === point[1]) return
  points.push(point)
}

export function pointerSample(e: { clientX: number; clientY: number; pressure: number }, toPoint: (clientX: number, clientY: number) => readonly number[]): number[] {
  const [x, y] = toPoint(e.clientX, e.clientY)
  return inkPoint(x!, y!, penPressure(e))
}

// Coalesced events carry the pen's full sample rate instead of one point per frame
export function appendPointerSamples(points: number[][], e: PointerEvent, toPoint: (clientX: number, clientY: number) => readonly number[]): void {
  for (const sample of e.getCoalescedEvents?.() ?? [e]) appendStrokePoint(points, pointerSample(sample, toPoint))
}

/** The finished stroke's points, or null when too short to keep. */
export function finishStroke(points: number[][], e: { type: string; clientX: number; clientY: number; pressure: number }, toPoint: (clientX: number, clientY: number) => readonly number[]): number[][] | null {
  // pointercancel and lostpointercapture often report 0, 0, which would draw a line to the origin
  if (e.type === "pointerup") appendStrokePoint(points, pointerSample(e, toPoint))
  return points.length >= 2 ? points : null
}

/**
 * What a press does with ink.
 *
 * - Touch never inks, the pen's eraser end always erases
 * - Otherwise only the primary button inks: a stylus even without a selected tool, the mouse needs one
 */
export function pointerInkRole(e: { pointerType: string; button: number; buttons: number }, tool: InkTool | null): "draw" | "erase" | null {
  if (e.pointerType === "touch") return null
  if (e.pointerType === "pen" && (e.button === 5 || (e.buttons & 32) !== 0)) return "erase"
  if (e.button !== 0) return null
  if (e.pointerType === "mouse" && !tool) return null
  return tool === "eraser" ? "erase" : "draw"
}

export function newStroke(points: number[][], { color, width, highlight }: { color: string; width: number; highlight: boolean }): StrokeData {
  return { id: canvasEntityId(), points, color, width, ...(highlight && { highlight: true }) }
}

// Committed strokes are immutable, and the eraser tests each of them on every pointermove
const strokeBoundsCache = new WeakMap<StrokeData, Bounds | null>()

function strokeBounds(s: StrokeData): Bounds | null {
  let b = strokeBoundsCache.get(s)
  if (b === undefined) {
    b = pointsBounds(s.points)
    strokeBoundsCache.set(s, b)
  }
  return b
}

// Straightened strokes have only 2 points, so the eraser hit-tests segments, not points
function distToSegment(px: number, py: number, ax: number, ay: number, bx: number, by: number): number {
  const dx = bx - ax
  const dy = by - ay
  const lenSq = dx * dx + dy * dy
  const t = lenSq === 0 ? 0 : Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / lenSq))
  return Math.hypot(px - (ax + t * dx), py - (ay + t * dy))
}

function isLineTouched(points: number[][], ex: number, ey: number, threshold: number): boolean {
  if (points.length === 1) return Math.hypot(points[0]![0]! - ex, points[0]![1]! - ey) < threshold
  return points.slice(1).some((end, index) => {
    const start = points[index]!
    return distToSegment(ex, ey, start[0]!, start[1]!, end[0]!, end[1]!) < threshold
  })
}

/** The strokes that survive an eraser of radius `threshold` at (ex, ey), all in canvas units. */
export function strokesAfterErase<Stroke extends StrokeData>(strokes: Stroke[], ex: number, ey: number, threshold: number): Stroke[] {
  return strokes.filter((stroke) => {
    const bounds = strokeBounds(stroke)
    if (!bounds || ex < bounds.minX - threshold || ex > bounds.maxX + threshold || ey < bounds.minY - threshold || ey > bounds.maxY + threshold) return true
    return !isLineTouched(stroke.points, ex, ey, threshold)
  })
}

/**
 * Ids of the shapes and connections an eraser of radius `threshold` touches at (ex, ey), all in canvas units.
 * A shape is touched at its outline only, so ink written inside it can be erased without it.
 */
export function diagramTouchedByEraser(shapes: readonly CanvasShape[], lines: ReadonlyMap<string, ConnectionLine>, ex: number, ey: number, threshold: number): Set<string> {
  const touchedShapes = shapes.filter((shape) => isLineTouched(outlinePoints(shape), ex, ey, threshold)).map(({ id }) => id)
  const touchedLines = [...lines].filter(([, { points }]) => isLineTouched(points, ex, ey, threshold)).map(([id]) => id)
  return new Set([...touchedShapes, ...touchedLines])
}
