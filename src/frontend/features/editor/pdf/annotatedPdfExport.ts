// Draws annotation ink into a PDF's pages as vector paths, for the annotated PDF download.
import { BlendMode, PDFDocument, concatTransformationMatrix, popGraphicsState, pushGraphicsState, rgb, type PDFPage } from "pdf-lib"
import { HIGHLIGHT_OPACITY, pointsBounds, splitHighlights, strokePath, type Bounds, type StrokeData } from "@/lib/drawing"
import { PAGE_UNITS, strokesByPage } from "./pdfInk"

type Matrix = [number, number, number, number, number, number]
type Point = [number, number]
interface QuadraticCurve { start: Point; control: Point; end: Point }

/** `pdf` with `strokes` drawn in. Pages grow to show ink in their margins; strokes without an existing page are dropped. */
export async function annotatedPdfBytes(pdf: ArrayBuffer | Uint8Array, strokes: readonly StrokeData[]): Promise<Uint8Array> {
  const document = await PDFDocument.load(pdf, { ignoreEncryption: true })
  const pages = document.getPages()
  for (const [pageNumber, pageStrokes] of strokesByPage([...strokes])) {
    const page = pageNumber === undefined ? undefined : pages[pageNumber - 1]
    if (!page) continue
    const { highlights, pen } = splitHighlights(pageStrokes)
    // Taken before the page is enlarged: the matrix depends on the page's boxes
    const matrix = pageUnitsMatrix(page)
    drawStrokes(page, matrix, highlights, true)
    drawStrokes(page, matrix, pen, false)
    enlargeToInk(page, matrix, pageStrokes)
  }
  return document.save()
}

function drawStrokes(page: PDFPage, matrix: Matrix, strokes: StrokeData[], highlight: boolean) {
  if (!strokes.length) return
  page.pushOperators(pushGraphicsState(), concatTransformationMatrix(...matrix))
  for (const stroke of strokes) {
    const path = cubicPath(strokePath(stroke))
    if (!path) continue
    page.drawSvgPath(path, {
      x: 0,
      y: 0,
      color: hexColor(stroke.color),
      ...(highlight && { opacity: HIGHLIGHT_OPACITY, blendMode: BlendMode.Multiply }),
    })
  }
  page.pushOperators(popGraphicsState())
}

function enlargeToInk(page: PDFPage, [a, b, c, d, e, f]: Matrix, strokes: StrokeData[]) {
  const outlinePoints = strokes.flatMap((stroke) => outlineCurves(strokePath(stroke)).flatMap(extremePoints))
  const ink = pointsBounds(outlinePoints.map(([x, y]) => [a * x - c * y + e, b * x - d * y + f]))
  if (!ink) return

  const visible = visibleBox(page)
  const isInkVisible = ink.minX >= visible.minX && ink.minY >= visible.minY && ink.maxX <= visible.maxX && ink.maxY <= visible.maxY
  if (isInkVisible) return

  const enlarged = union(visible, ink)
  const media = union(boxBounds(page.getMediaBox()), enlarged)
  page.setMediaBox(media.minX, media.minY, media.maxX - media.minX, media.maxY - media.minY)
  page.setCropBox(enlarged.minX, enlarged.minY, enlarged.maxX - enlarged.minX, enlarged.maxY - enlarged.minY)
}

/** The part of the page pdf.js shows. */
function visibleBox(page: PDFPage): Bounds {
  const media = boxBounds(page.getMediaBox())
  const crop = boxBounds(page.getCropBox())
  const visible = {
    minX: Math.max(media.minX, crop.minX),
    minY: Math.max(media.minY, crop.minY),
    maxX: Math.min(media.maxX, crop.maxX),
    maxY: Math.min(media.maxY, crop.maxY),
  }
  const isOverlapping = visible.minX < visible.maxX && visible.minY < visible.maxY
  return isOverlapping ? visible : media
}

// A PDF box may store its corners in any order
function boxBounds({ x, y, width, height }: { x: number; y: number; width: number; height: number }): Bounds {
  return { minX: Math.min(x, x + width), minY: Math.min(y, y + height), maxX: Math.max(x, x + width), maxY: Math.max(y, y + height) }
}

function union(a: Bounds, b: Bounds): Bounds {
  return { minX: Math.min(a.minX, b.minX), minY: Math.min(a.minY, b.minY), maxX: Math.max(a.maxX, b.maxX), maxY: Math.max(a.maxY, b.maxY) }
}

/** Points whose bounds are the curve's: its ends and where it turns back in x or y. */
function extremePoints({ start, control, end }: QuadraticCurve): Point[] {
  const turns = [0, 1]
    .map((axis) => (start[axis]! - control[axis]!) / (start[axis]! - 2 * control[axis]! + end[axis]!))
    .filter((t) => t > 0 && t < 1)
  const at = (t: number, axis: 0 | 1) => (1 - t) ** 2 * start[axis] + 2 * t * (1 - t) * control[axis] + t ** 2 * end[axis]
  return [start, end, ...turns.map((t): Point => [at(t, 0), at(t, 1)])]
}

// pdf-lib reflects the control point of `T` wrongly and only approximates quadratics, so the outline is drawn as cubics
export function cubicPath(d: string): string {
  const curves = outlineCurves(d)
  if (!curves.length) return ""
  const cubics = curves.map(({ start, control, end }) => {
    const towardsControl = ([x, y]: Point) => [x + (2 / 3) * (control[0] - x), y + (2 / 3) * (control[1] - y)].map(fixed).join(",")
    return `C${towardsControl(start)} ${towardsControl(end)} ${end.join(",")}`
  })
  return `M${curves[0]!.start.join(",")} ${cubics.join(" ")} Z`
}

function outlineCurves(d: string): QuadraticCurve[] {
  const numbers = d.match(/-?\d*\.?\d+(?:e[-+]?\d+)?/gi)?.map(Number) ?? []
  if (numbers.length < 6 || !/^M/.test(d)) return []
  const curves: QuadraticCurve[] = []
  let start: Point = [numbers[0]!, numbers[1]!]
  let control: Point = [numbers[2]!, numbers[3]!]
  for (let i = 4; i + 1 < numbers.length; i += 2) {
    if (i > 4) control = [2 * start[0] - control[0], 2 * start[1] - control[1]]
    const end: Point = [numbers[i]!, numbers[i + 1]!]
    curves.push({ start, control, end })
    start = end
  }
  return curves
}

const fixed = (value: number) => value.toFixed(2)

/** From `drawSvgPath`'s space (stroke units from the displayed page's top left, y up) to PDF user space. */
export function pageUnitsMatrix(page: PDFPage): Matrix {
  const { minX, minY, maxX, maxY } = visibleBox(page)
  const rotation = ((page.getRotation().angle % 360) + 360) % 360
  const sideways = rotation === 90 || rotation === 270
  const s = (sideways ? maxY - minY : maxX - minX) / PAGE_UNITS
  switch (rotation) {
    case 90: return [0, s, -s, 0, minX, minY]
    case 180: return [-s, 0, 0, -s, maxX, minY]
    case 270: return [0, -s, s, 0, maxX, maxY]
    default: return [s, 0, 0, s, minX, maxY]
  }
}

function hexColor(color: string) {
  const match = /^#?([0-9a-f]{6})$/i.exec(color.trim())
  const value = match ? parseInt(match[1]!, 16) : 0
  return rgb(((value >> 16) & 255) / 255, ((value >> 8) & 255) / 255, (value & 255) / 255)
}
