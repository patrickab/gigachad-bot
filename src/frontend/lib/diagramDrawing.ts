// Draws the shapes and connections of a canvas diagram as plain paths and text lines, for the screen and for exports alike.
import type { CanvasShape, DiagramColor } from "@/lib/domain/canvasDocument"
import { isSeeThrough, type ConnectionLine, type DiagramLook } from "@/lib/domain/diagramGeometry"
import { arrowHeadPath, type Point, type Rect } from "@/lib/domain/edgeRouting"

/** One path to paint. "paper" is the canvas's own colour, "hue" that of the shape or connection. */
export interface DrawnPath {
  d: string
  fill?: "paper" | "hue"
  strokeWidth?: number
  opacity?: number
  dash?: number[]
}

export interface TextLayout {
  lines: string[]
  fontSize: number
  lineHeight: number
}

/** The hues on white, for exports. On screen `--diagram-<color>` follows the theme. */
export const DIAGRAM_COLORS_ON_WHITE: Record<DiagramColor, string> = {
  grey: "#6b645d", teal: "#0e8a90", green: "#16a34a", blue: "#2563eb", violet: "#7c4ddb", orange: "#c86a10", yellow: "#a87f08", red: "#dc2626",
}

const CORNER_RADIUS = 9
const STICKY_RADIUS = 2
const HATCH_GAP = 8
const FONT_SIZE: Record<DiagramLook, number> = { sketch: 17, clean: 14.5 }
const LINE_HEIGHT = 1.28
// Share of the width that text may fill
const TEXT_SHARE: Record<CanvasShape["kind"], number> = { box: 0.9, sticky: 0.9, ellipse: 0.76, diamond: 0.66 }

/** The same numbers in [-1, 1) for the same text, so that a drawing keeps its wobble. */
function wobbleOf(text: string): () => number {
  let state = 7
  for (const character of text) state = (state * 31 + character.charCodeAt(0)) >>> 0
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0
    return state / 2 ** 31 - 1
  }
}

const at = (x: number, y: number) => `${x.toFixed(2)} ${y.toFixed(2)}`

/** A closed outline as corner points, each with the radius it is rounded by. */
function cornersOf({ kind, x, y, width, height }: Pick<CanvasShape, "kind" | "x" | "y" | "width" | "height">): { points: Point[]; radius: number } {
  if (kind === "diamond") {
    return {
      points: [{ x: x + width / 2, y }, { x: x + width, y: y + height / 2 }, { x: x + width / 2, y: y + height }, { x, y: y + height / 2 }],
      radius: 4,
    }
  }
  return {
    points: [{ x, y }, { x: x + width, y }, { x: x + width, y: y + height }, { x, y: y + height }],
    radius: Math.min(kind === "sticky" ? STICKY_RADIUS : CORNER_RADIUS, width / 2, height / 2),
  }
}

const NO_WOBBLE = () => 0

function roundedOutline({ points, radius }: { points: Point[]; radius: number }, wobble: () => number): string {
  const jitter = (point: Point, amount: number): Point => ({ x: point.x + wobble() * amount, y: point.y + wobble() * amount })
  const sides = points.map((start, index) => {
    const end = points[(index + 1) % points.length]!
    const length = Math.hypot(end.x - start.x, end.y - start.y) || 1
    const along = { x: (end.x - start.x) / length, y: (end.y - start.y) / length }
    const inset = Math.min(radius, length / 2)
    const from = jitter({ x: start.x + along.x * inset, y: start.y + along.y * inset }, 0.9)
    const to = jitter({ x: end.x - along.x * inset, y: end.y - along.y * inset }, 0.9)
    const bow = Math.min(2.2, length * 0.012)
    const middle = jitter({ x: (from.x + to.x) / 2, y: (from.y + to.y) / 2 }, bow)
    return { from, middle, to, corner: end }
  })
  const [first] = sides
  const drawn = sides.map(({ middle, to, corner }, index) => {
    const next = sides[(index + 1) % sides.length]!
    // The control point makes the line pass through `middle`
    const from = sides[index]!.from
    const control = { x: 2 * middle.x - (from.x + to.x) / 2, y: 2 * middle.y - (from.y + to.y) / 2 }
    return `Q${at(control.x, control.y)} ${at(to.x, to.y)}Q${at(corner.x, corner.y)} ${at(next.from.x, next.from.y)}`
  })
  return `M${at(first!.from.x, first!.from.y)}${drawn.join("")}Z`
}

/** The outline of a `width` x `height` card traced twice by hand, always the same for the same `id`. */
export function sketchedFrame(id: string, width: number, height: number): string[] {
  const frame = cornersOf({ kind: "box", x: 0, y: 0, width, height })
  const wobble = wobbleOf(id)
  return [roundedOutline(frame, wobble), roundedOutline(frame, wobble)]
}

const QUARTER_ARC = 0.5523 // control distance that makes a cubic a quarter circle

function ellipseOutline({ x, y, width, height }: CanvasShape, wobble: () => number): string {
  const centre = { x: x + width / 2, y: y + height / 2 }
  const amount = Math.min(2.4, Math.min(width, height) * 0.025)
  const radii = Array.from({ length: 4 }, () => ({ x: width / 2 + wobble() * amount, y: height / 2 + wobble() * amount }))
  const directions = [{ x: 1, y: 0 }, { x: 0, y: 1 }, { x: -1, y: 0 }, { x: 0, y: -1 }]
  const anchors = directions.map((direction, index) => ({ x: centre.x + direction.x * radii[index]!.x, y: centre.y + direction.y * radii[index]!.y }))
  const arcs = directions.map((direction, index) => {
    const next = directions[(index + 1) % 4]!
    const from = anchors[index]!
    const to = anchors[(index + 1) % 4]!
    const reach = { x: (width / 2) * QUARTER_ARC, y: (height / 2) * QUARTER_ARC }
    return `C${at(from.x + next.x * reach.x, from.y + next.y * reach.y)} ${at(to.x + direction.x * reach.x, to.y + direction.y * reach.y)} ${at(to.x, to.y)}`
  })
  return `M${at(anchors[0]!.x, anchors[0]!.y)}${arcs.join("")}Z`
}

export function shapeOutline(shape: CanvasShape, wobble: () => number = NO_WOBBLE): string {
  return shape.kind === "ellipse" ? ellipseOutline(shape, wobble) : roundedOutline(cornersOf(shape), wobble)
}

const ELLIPSE_SEGMENTS = 32

/** The closed outline of `shape` as [x, y] points, joined by straight segments. */
export function outlinePoints(shape: CanvasShape): number[][] {
  if (shape.kind !== "ellipse") {
    const corners = cornersOf(shape).points.map(({ x, y }) => [x, y])
    return [...corners, corners[0]!]
  }
  const { x, y, width, height } = shape
  return Array.from({ length: ELLIPSE_SEGMENTS + 1 }, (_, index) => {
    const angle = (index / ELLIPSE_SEGMENTS) * 2 * Math.PI
    return [x + (width / 2) * (1 + Math.cos(angle)), y + (height / 2) * (1 + Math.sin(angle))]
  })
}

/** Half the width of `shape` at height `y`, as a share of its half width. */
function halfWidthShare(shape: CanvasShape, y: number): number {
  const fromCentre = Math.min(1, Math.abs((y - shape.y - shape.height / 2) / (shape.height / 2)))
  if (shape.kind === "ellipse") return Math.sqrt(1 - fromCentre ** 2)
  return shape.kind === "diamond" ? 1 - fromCentre : 1
}

function isInside(shape: CanvasShape, { x, y }: Point): boolean {
  if (y < shape.y || y > shape.y + shape.height) return false
  return Math.abs(x - shape.x - shape.width / 2) <= (shape.width / 2) * halfWidthShare(shape, y)
}

/** Diagonal pencil lines filling the shape. */
function hatching(shape: CanvasShape, wobble: () => number): string {
  const { x, y, width, height } = shape
  const step = 2
  const lines: string[] = []
  for (let shift = HATCH_GAP; shift < width + height; shift += HATCH_GAP) {
    // Down-left along the diagonal x + y = shift; every shape is convex, so it is inside in one piece
    const inside: Point[] = []
    for (let down = Math.max(0, shift - width); down <= Math.min(height, shift); down += step) {
      const point = { x: x + shift - down, y: y + down }
      if (isInside(shape, point)) inside.push(point)
    }
    const from = inside[1]
    const to = inside.at(-2)
    if (from && to && to.y - from.y > step) lines.push(`M${at(from.x + wobble(), from.y + wobble())}L${at(to.x + wobble(), to.y + wobble())}`)
  }
  return lines.join("")
}

export function drawnShape(shape: CanvasShape, look: DiagramLook): DrawnPath[] {
  const outline = shapeOutline(shape)
  const paths: DrawnPath[] = isSeeThrough(shape) ? [] : [{ d: outline, fill: "paper" }]
  const isSketch = look === "sketch"
  const wobble = wobbleOf(shape.id)

  if (shape.kind === "sticky") paths.push({ d: outline, fill: "hue", opacity: 0.28 })
  else if (shape.fill === "tint") paths.push({ d: outline, fill: "hue", opacity: 0.13 })
  else if (shape.fill === "hatch" && isSketch) paths.push({ d: hatching(shape, wobble), strokeWidth: 1, opacity: 0.4 })
  else if (shape.fill === "hatch") paths.push({ d: outline, fill: "hue", opacity: 0.24 })

  if (!isSketch) return [...paths, { d: outline, strokeWidth: 1.25, opacity: 0.8 }]
  // Two passes of the pen that do not quite meet
  return [...paths, { d: shapeOutline(shape, wobble), strokeWidth: 1.5 }, { d: shapeOutline(shape, wobble), strokeWidth: 1, opacity: 0.6 }]
}

export function drawnConnection({ path, tip, behindTip }: ConnectionLine, isDashed: boolean): DrawnPath[] {
  const line: DrawnPath = { d: path, strokeWidth: 1.4, ...(isDashed && { dash: [7, 6] }) }
  return [line, { d: arrowHeadPath(tip, behindTip), fill: "hue", strokeWidth: 1 }]
}

const LABEL_PADDING = 6

/** The gap a connection's line leaves for its label. */
export function labelGap(label: string, { x, y }: Point, look: DiagramLook, measure: (text: string) => number): Rect {
  const width = measure(label) + 2 * LABEL_PADDING
  const height = FONT_SIZE[look] + LABEL_PADDING
  return { x: x - width / 2, y: y - height / 2, width, height }
}

/** `text` broken into lines of at most `maxWidth`; a longer word keeps its own line. */
export function wrapText(text: string, maxWidth: number, measure: (text: string) => number): string[] {
  return text.split("\n").flatMap((paragraph) => {
    const lines: string[] = []
    let line = ""
    for (const word of paragraph.split(" ")) {
      const longer = line ? `${line} ${word}` : word
      if (line && measure(longer) > maxWidth) {
        lines.push(line)
        line = word
      } else {
        line = longer
      }
    }
    return [...lines, line]
  })
}

export function diagramFontSize(look: DiagramLook): number {
  return FONT_SIZE[look]
}

/** As a CSS value. */
export function diagramFontFamily(look: DiagramLook): string {
  return look === "sketch" ? "var(--font-handwriting), cursive" : "var(--font-sans), system-ui, sans-serif"
}

/** As a value for a drawing context, which resolves no CSS variables. */
export function resolvedFont(look: DiagramLook, fontSize = FONT_SIZE[look]): string {
  const variable = look === "sketch" ? "--font-handwriting" : "--font-sans"
  const name = getComputedStyle(document.documentElement).getPropertyValue(variable).trim()
  const fallback = look === "sketch" ? "cursive" : "system-ui, sans-serif"
  return `${fontSize}px ${name ? `${name}, ` : ""}${fallback}`
}

const AVERAGE_GLYPH_WIDTH = 0.5 // of the font size, where nothing can measure

/** Gives a text's width at `diagramFontSize`. */
export function diagramTextMeasure(look: DiagramLook): (text: string) => number {
  const context = typeof document === "undefined" ? null : document.createElement("canvas").getContext("2d")
  if (!context) return (text) => text.length * FONT_SIZE[look] * AVERAGE_GLYPH_WIDTH
  context.font = resolvedFont(look)
  return (text) => context.measureText(text).width
}

const TEXT_PADDING = 22

/** The height `shape` needs to hold its text. */
export function fittingHeight(shape: CanvasShape, look: DiagramLook, measure: (text: string) => number): number {
  const { lines, lineHeight } = layoutShapeText(shape, look, measure)
  const hasPointedSides = shape.kind === "diamond" || shape.kind === "ellipse"
  return Math.ceil((lines.length * lineHeight) / (hasPointedSides ? 0.62 : 1) + TEXT_PADDING)
}

/** `measure` gives a text's width at `diagramFontSize`. */
export function layoutShapeText(shape: CanvasShape, look: DiagramLook, measure: (text: string) => number): TextLayout {
  const fontSize = FONT_SIZE[look]
  const lines = shape.text ? wrapText(shape.text, shape.width * TEXT_SHARE[shape.kind], measure) : []
  return { lines, fontSize, lineHeight: fontSize * LINE_HEIGHT }
}

/** The box around a shape's text, null without one. */
export function shapeTextBox(shape: CanvasShape, look: DiagramLook, measure: (text: string) => number): Rect | null {
  if (!shape.text) return null
  const { lines, lineHeight } = layoutShapeText(shape, look, measure)
  const width = Math.max(...lines.map(measure))
  const height = lines.length * lineHeight
  return { x: shape.x + (shape.width - width) / 2, y: shape.y + (shape.height - height) / 2, width, height }
}
