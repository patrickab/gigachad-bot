// Freehand ink shared by the canvas surfaces: stroke data, outlines, colours and bounds.
import { getStroke } from "perfect-freehand"

export interface StrokeData {
  id: string
  /** Each point is [x, y, pressure?]; pressure defaults to 0.5 when drawing. */
  points: number[][]
  color: string
  width: number
  /** Highlighter stroke: constant width, translucent, under the pen ink. */
  highlight?: boolean
  /** PDF page the stroke is anchored to, in page units; set only on PDF-annotation documents. */
  page?: number
}

export function pointInPolygon(x: number, y: number, poly: [number, number][]): boolean {
  let inside = false
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i]!
    const [xj, yj] = poly[j]!
    if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside
  }
  return inside
}

export const DEFAULT_PEN_COLOR = "#000000"

/** The pen's preset colours as stored, which are those for white paper. */
const THEMED_INK: Partial<Record<string, string>> = {
  [DEFAULT_PEN_COLOR]: "var(--ink)",
  "#dc2626": "var(--diagram-red)",
  "#16a34a": "var(--diagram-green)",
  "#2563eb": "var(--diagram-blue)",
}

/** Display colour of stored ink: the pen's presets follow the theme, so that they stay readable on a dark canvas. */
export function inkColor(color: string): string {
  return THEMED_INK[color] ?? color
}

export const HIGHLIGHT_OPACITY = 0.4

export function splitHighlights<Stroke extends StrokeData>(strokes: readonly Stroke[]): { highlights: Stroke[]; pen: Stroke[] } {
  return { highlights: strokes.filter((stroke) => stroke.highlight), pen: strokes.filter((stroke) => !stroke.highlight) }
}

export const STROKE_OPTIONS = {
  smoothing: 0.5,
  streamline: 0.5,
  simulatePressure: false,
  last: true,
} as const

// A marker keeps its width regardless of pressure.
const HIGHLIGHT_STROKE_OPTIONS = { ...STROKE_OPTIONS, thinning: 0 }

function outlinePath(points: number[][]): string {
  const len = points.length
  if (len < 4) return ""

  const avg = (a: number, b: number) => (a + b) / 2

  let a = points[0]!
  let b = points[1]!
  const c = points[2]!

  let result = `M${a[0]!.toFixed(2)},${a[1]!.toFixed(2)} Q${b[0]!.toFixed(2)},${b[1]!.toFixed(2)} ${avg(b[0], c[0]).toFixed(2)},${avg(b[1], c[1]).toFixed(2)} T`

  for (let i = 2, max = len - 1; i < max; i++) {
    a = points[i]!
    b = points[i + 1]!
    result += `${avg(a[0], b[0]).toFixed(2)},${avg(a[1], b[1]).toFixed(2)} `
  }

  return `${result}Z`
}

/** SVG path of a freehand stroke's outline, "" when the stroke is too short to outline. */
export function strokeOutlinePath(points: number[][], size: number, options: Parameters<typeof getStroke>[1] = STROKE_OPTIONS): string {
  return outlinePath(getStroke(points, { ...options, size }))
}

export function inkOutlinePath(points: number[][], size: number, highlight: boolean): string {
  return strokeOutlinePath(points, size, highlight ? HIGHLIGHT_STROKE_OPTIONS : STROKE_OPTIONS)
}

// Cached per object: a committed stroke must not be mutated
const strokePathCache = new WeakMap<StrokeData, string>()

export function strokePath(stroke: StrokeData): string {
  let d = strokePathCache.get(stroke)
  if (d === undefined) {
    d = inkOutlinePath(stroke.points, stroke.width, !!stroke.highlight)
    strokePathCache.set(stroke, d)
  }
  return d
}

/** Pen pressure of a pointer event, with a mid value for mice and pens that report none. */
export function penPressure(e: { pressure: number }): number {
  return e.pressure > 0 ? e.pressure : 0.5
}

const round = (value: number, decimals: number) => Math.round(value * 10 ** decimals) / 10 ** decimals

/** A stroke point as stored: x/y rounded to 0.01 units, pressure to 0.001. */
export function inkPoint(x: number, y: number, pressure: number): number[] {
  return [round(x, 2), round(y, 2), round(pressure, 3)]
}

export interface Bounds { minX: number; minY: number; maxX: number; maxY: number }

export function pointsBounds(points: Iterable<readonly number[]>): Bounds | null {
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity
  for (const [x, y] of points) {
    if (x! < minX) minX = x!
    if (x! > maxX) maxX = x!
    if (y! < minY) minY = y!
    if (y! > maxY) maxY = y!
  }
  return minX === Infinity ? null : { minX, minY, maxX, maxY }
}

/** Whether two spaces share any point, touching edges included. */
export function boundsOverlap(first: Bounds, second: Bounds): boolean {
  return first.minX <= second.maxX && first.maxX >= second.minX && first.minY <= second.maxY && first.maxY >= second.minY
}

// Cached per object, as the outlines are
const strokeBoundsCache = new WeakMap<StrokeData, Bounds | null>()

/** The space of a stroke's points, without its width; null for one without points. */
export function strokeBounds(stroke: StrokeData): Bounds | null {
  let bounds = strokeBoundsCache.get(stroke)
  if (bounds === undefined) {
    bounds = pointsBounds(stroke.points)
    strokeBoundsCache.set(stroke, bounds)
  }
  return bounds
}

