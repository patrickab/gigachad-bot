import { inkPoint, pointInPolygon, pointsBounds, type StrokeData } from "@/lib/drawing"

// The lasso keeps its freehand shape — that outline is what you drag to move, and it
// deforms along with the ink when scaled. A single handle at the shape's bottom-right
// resizes diagonally, anchored at the top-left. Stroke `width` is never touched by a
// scale — squeezing a drawing must not thin the pen that drew it.
export interface SelBox { x: number; y: number; w: number; h: number }
export type Poly = [number, number][]

const LASSO_COVERAGE = 0.6 // share of a stroke's length that must fall inside the lasso to select it
const COVERAGE_SAMPLES = 64 // how finely a stroke's length is measured
const SELECTION_MIN = 24 // canvas units — selection box can be squeezed no smaller

export function polyBounds(poly: Poly): SelBox | null {
  const bounds = pointsBounds(poly)
  return bounds && { x: bounds.minX, y: bounds.minY, w: bounds.maxX - bounds.minX, h: bounds.maxY - bounds.minY }
}

// The bottom-right handle: top-left stays put, both axes scale independently. Clamped to
// SELECTION_MIN so the shape can't collapse (zero width ⇒ infinite scale factor) or flip.
export function resizeBox(b: SelBox, dx: number, dy: number): SelBox {
  return { x: b.x, y: b.y, w: Math.max(SELECTION_MIN, b.w + dx), h: Math.max(SELECTION_MIN, b.h + dy) }
}

// Map a point from one box into another. Pure scale+translate — `width` is not a factor.
function remap(p: number[], from: SelBox, to: SelBox): number[] {
  return [
    to.x + (p[0]! - from.x) * (to.w / from.w),
    to.y + (p[1]! - from.y) * (to.h / from.h),
    p[2] ?? 0.5,
  ]
}

export function scalePoly(poly: Poly, from: SelBox, to: SelBox): Poly {
  return poly.map((p) => { const [x, y] = remap(p, from, to); return [x!, y!] as [number, number] })
}

// Rewrite a stroke's geometry from one selection box into another. `width` is carried
// over deliberately untouched: squeezing a drawing must not thin the pen that drew it.
export function scaleStroke(stroke: StrokeData, points: number[][], from: SelBox, to: SelBox): StrokeData {
  return { ...stroke, points: points.map((p) => { const [x, y, pressure] = remap(p, from, to); return inkPoint(x!, y!, pressure!) }) }
}

/** The share of the stroke's drawn length that lies inside `lasso`, from 0 to 1. */
function coveredShare(points: number[][], lasso: Poly): number {
  const segments = points.slice(1).map((end, index) => {
    const start = points[index]!
    return { start, end, length: Math.hypot(end[0]! - start[0]!, end[1]! - start[1]!) }
  })
  const totalLength = segments.reduce((sum, { length }) => sum + length, 0)
  if (totalLength === 0) return points[0] && pointInPolygon(points[0][0]!, points[0][1]!, lasso) ? 1 : 0

  let coveredLength = 0
  for (const { start, end, length } of segments) {
    const pieceCount = Math.ceil((length / totalLength) * COVERAGE_SAMPLES)
    for (let piece = 0; piece < pieceCount; piece++) {
      const progress = (piece + 0.5) / pieceCount
      const x = start[0]! + (end[0]! - start[0]!) * progress
      const y = start[1]! + (end[1]! - start[1]!) * progress
      if (pointInPolygon(x, y, lasso)) coveredLength += length / pieceCount
    }
  }
  return coveredLength / totalLength
}

/** Ids of the strokes that lie mostly inside `lasso`. */
export function strokesInLasso(strokes: StrokeData[], lasso: Poly): Set<string> {
  return new Set(strokes.filter(({ points }) => coveredShare(points, lasso) > LASSO_COVERAGE).map(({ id }) => id))
}
