// Geometry of the lasso selection: which strokes and shapes a lasso picks, and how they and the lasso scale with it.
import { MIN_SHAPE_HEIGHT, MIN_SHAPE_WIDTH, type CanvasDrawing, type CanvasShape } from "@/lib/domain/canvasDocument"
import { outlinePoints } from "@/lib/diagramDrawing"
import { boundsOverlap, inkPoint, pointInPolygon, pointsBounds, strokeBounds, type Bounds, type StrokeData } from "@/lib/drawing"

export interface SelBox { x: number; y: number; w: number; h: number }
export type Poly = [number, number][]

const LASSO_COVERAGE = 0.6 // share of a line's length that must fall inside the lasso to select what it draws
const COVERAGE_SAMPLES = 64 // how finely a line's length is measured
const SELECTION_MIN = 24 // canvas units — selection box can be squeezed no smaller

export function polyBounds(poly: Poly): SelBox | null {
  const bounds = pointsBounds(poly)
  return bounds && { x: bounds.minX, y: bounds.minY, w: bounds.maxX - bounds.minX, h: bounds.maxY - bounds.minY }
}

// The minimum keeps the box from collapsing, which would scale by infinity, or flipping
export function resizeBox(b: SelBox, dx: number, dy: number): SelBox {
  return { x: b.x, y: b.y, w: Math.max(SELECTION_MIN, b.w + dx), h: Math.max(SELECTION_MIN, b.h + dy) }
}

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

// The stroke's width stays: squeezing a drawing must not thin the pen that drew it
function scaleStroke(stroke: StrokeData, points: number[][], from: SelBox, to: SelBox): StrokeData {
  return { ...stroke, points: points.map((p) => { const [x, y, pressure] = remap(p, from, to); return inkPoint(x!, y!, pressure!) }) }
}

function scaledBox({ x, y, width, height }: CanvasShape, from: SelBox, to: SelBox): Pick<CanvasShape, "x" | "y" | "width" | "height"> {
  const [left, top] = remap([x, y], from, to)
  return {
    x: left!,
    y: top!,
    // A shape already below the minimum keeps its size when it is only moved
    width: Math.max(Math.min(MIN_SHAPE_WIDTH, width), width * (to.w / from.w)),
    height: Math.max(Math.min(MIN_SHAPE_HEIGHT, height), height * (to.h / from.h)),
  }
}

/** The share of the line's drawn length that lies inside `lasso`, from 0 to 1. */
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

/** A test for whether a line, which takes the space `lineBounds`, lies mostly inside `lasso`. */
function mostlyInsideTest(lasso: Poly): (points: number[][], lineBounds: Bounds | null) => boolean {
  const lassoBounds = pointsBounds(lasso)
  return (points, lineBounds) => {
    // A line beyond the lasso's bounds has no length inside it, which spares the costly measuring
    const isNearLasso = lineBounds !== null && lassoBounds !== null && boundsOverlap(lineBounds, lassoBounds)
    return isNearLasso && coveredShare(points, lasso) > LASSO_COVERAGE
  }
}

/** Ids of the strokes that lie mostly inside `lasso`. */
export function strokesInLasso(strokes: StrokeData[], lasso: Poly): Set<string> {
  const isMostlyInside = mostlyInsideTest(lasso)
  return new Set(strokes.filter((stroke) => isMostlyInside(stroke.points, strokeBounds(stroke))).map(({ id }) => id))
}

/** Ids of the shapes whose outline lies mostly inside `lasso`. */
export function shapesInLasso(shapes: CanvasShape[], lasso: Poly): Set<string> {
  const isMostlyInside = mostlyInsideTest(lasso)
  const isShapeMostlyInside = (shape: CanvasShape) => {
    const outline = outlinePoints(shape)
    return isMostlyInside(outline, pointsBounds(outline))
  }
  return new Set(shapes.filter(isShapeMostlyInside).map(({ id }) => id))
}

/** The shapes with those among `originals` placed as their original, scaled from one box to the other. */
export function scaleShapes(shapes: CanvasShape[], originals: CanvasShape[], from: SelBox, to: SelBox): CanvasShape[] {
  const originalShapes = new Map(originals.map((shape) => [shape.id, shape]))
  return shapes.map((shape) => {
    const original = originalShapes.get(shape.id)
    return original ? { ...shape, ...scaledBox(original, from, to) } : shape
  })
}

/** The strokes and shapes with those that `originals` holds placed as their original, scaled from one box to the other. */
export function scaleDrawn({ strokes, shapes }: Pick<CanvasDrawing, "strokes" | "shapes">, originals: CanvasDrawing, from: SelBox, to: SelBox): Pick<CanvasDrawing, "strokes" | "shapes"> {
  const originalStrokes = new Map(originals.strokes.map((stroke) => [stroke.id, stroke]))
  return {
    strokes: strokes.map((stroke) => {
      const original = originalStrokes.get(stroke.id)
      return original ? scaleStroke(stroke, original.points, from, to) : stroke
    }),
    shapes: scaleShapes(shapes, originals.shapes, from, to),
  }
}
