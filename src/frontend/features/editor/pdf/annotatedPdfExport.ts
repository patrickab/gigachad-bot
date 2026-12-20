// Bakes PDF annotation ink into the PDF's pages as vector paths, for the annotated PDF download.
import { BlendMode, PDFDocument, concatTransformationMatrix, popGraphicsState, pushGraphicsState, rgb, type PDFPage } from "pdf-lib"
import { splitHighlights, strokePath, type StrokeData } from "@/lib/drawing"
import { PAGE_UNITS, strokesByPage } from "./pdfInk"

/** Highlighter look on paper, as `.ink-highlight` in globals.css. */
const HIGHLIGHT_OPACITY = 0.4

/** `pdf` with `strokes` drawn into its pages as vector paths, highlights blended under the pen ink. Strokes without a page or on a missing page are dropped. */
export async function annotatedPdfBytes(pdf: ArrayBuffer | Uint8Array, strokes: readonly StrokeData[]): Promise<Uint8Array> {
  const document = await PDFDocument.load(pdf, { ignoreEncryption: true })
  const pages = document.getPages()
  for (const [pageNumber, pageStrokes] of strokesByPage([...strokes])) {
    const page = pageNumber === undefined ? undefined : pages[pageNumber - 1]
    if (!page) continue
    const { highlights, pen } = splitHighlights(pageStrokes)
    drawStrokes(page, highlights, true)
    drawStrokes(page, pen, false)
  }
  return document.save()
}

function drawStrokes(page: PDFPage, strokes: StrokeData[], highlight: boolean) {
  if (!strokes.length) return
  page.pushOperators(pushGraphicsState(), concatTransformationMatrix(...pageUnitsMatrix(page)))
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

/** A stroke outline (`M`, one `Q`, then smooth `T` quadratics, `Z`) as exact cubics: pdf-lib's `T` reflects the control point wrongly and draws quadratics as approximations. */
export function cubicPath(d: string): string {
  const numbers = d.match(/-?\d*\.?\d+(?:e[-+]?\d+)?/gi)?.map(Number) ?? []
  if (numbers.length < 6 || !/^M/.test(d)) return ""
  let [x, y, cx, cy] = numbers as [number, number, number, number]
  let result = `M${x},${y}`
  for (let i = 4; i + 1 < numbers.length; i += 2) {
    if (i > 4) [cx, cy] = [2 * x - cx, 2 * y - cy]
    const [nx, ny] = [numbers[i]!, numbers[i + 1]!]
    const c1 = [x + (2 / 3) * (cx - x), y + (2 / 3) * (cy - y)]
    const c2 = [nx + (2 / 3) * (cx - nx), ny + (2 / 3) * (cy - ny)]
    result += ` C${c1.map(fixed).join(",")} ${c2.map(fixed).join(",")} ${nx},${ny}`
    ;[x, y] = [nx, ny]
  }
  return `${result} Z`
}

const fixed = (value: number) => value.toFixed(2)

/** Matrix from the space `drawSvgPath` draws in (x right, y up, stroke units from the displayed page's top left) to PDF user space, for the crop box and rotation pdf.js displays. */
export function pageUnitsMatrix(page: PDFPage): [number, number, number, number, number, number] {
  const { x, y, width, height } = page.getCropBox()
  const rotation = ((page.getRotation().angle % 360) + 360) % 360
  const sideways = rotation === 90 || rotation === 270
  const s = (sideways ? height : width) / PAGE_UNITS
  switch (rotation) {
    case 90: return [0, s, -s, 0, x, y]
    case 180: return [-s, 0, 0, -s, x + width, y]
    case 270: return [0, -s, s, 0, x + width, y + height]
    default: return [s, 0, 0, s, x, y + height]
  }
}

function hexColor(color: string) {
  const match = /^#?([0-9a-f]{6})$/i.exec(color.trim())
  const value = match ? parseInt(match[1]!, 16) : 0
  return rgb(((value >> 16) & 255) / 255, ((value >> 8) & 255) / 255, (value & 255) / 255)
}
