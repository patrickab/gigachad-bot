// The downloaded PDF with the user's ink: where strokes land on a page, that margin ink stays visible, their shape, and the file's name.
// @vitest-environment node
import { describe, expect, it } from "vitest"
import { PDFDocument, PDFRawStream, decodePDFRawStream, degrees } from "pdf-lib"
import type { StrokeData } from "@/lib/drawing"
import { annotatedPdfBytes, cubicPath, pageUnitsMatrix } from "../annotatedPdfExport"
import { PAGE_UNITS, annotatedFileName } from "../pdfInk"

const stroke = (page: number | undefined, extra: Partial<StrokeData> = {}): StrokeData => ({
  id: `s${page}`,
  points: [[10, 10, 0.5], [40, 20, 0.5], [80, 40, 0.5], [120, 60, 0.5], [160, 80, 0.5]],
  color: "#dc2626",
  width: 5,
  page,
  ...extra,
})

async function twoPagePdf(): Promise<Uint8Array> {
  const document = await PDFDocument.create()
  document.addPage([600, 800])
  document.addPage([600, 800])
  return document.save({ useObjectStreams: false })
}

async function pageContent(bytes: Uint8Array, index: number): Promise<string> {
  const document = await PDFDocument.load(bytes)
  const contents = document.getPages()[index]!.node.Contents()
  if (!contents) return ""
  const streams = "asArray" in contents ? contents.asArray() : [contents]
  return streams.map((ref) => {
    const stream = document.context.lookup(ref)
    return stream instanceof PDFRawStream ? new TextDecoder().decode(decodePDFRawStream(stream).decode()) : ""
  }).join("\n")
}

describe("annotatedPdfBytes", () => {
  it("draws each stroke into its own page, highlights translucent, and drops strokes without a page", async () => {
    const bytes = await annotatedPdfBytes(await twoPagePdf(), [
      stroke(2),
      stroke(2, { id: "h", highlight: true, color: "#facc15", width: 16 }),
      stroke(undefined),
      stroke(9),
    ])
    expect(await pageContent(bytes, 0)).not.toMatch(/ f\b/)
    const second = await pageContent(bytes, 1)
    // Red pen fill and yellow highlight fill, scaled from page units to the 600pt page.
    const red = `${0xdc / 255} ${0x26 / 255} ${0x26 / 255} rg`
    const yellow = `${0xfa / 255} ${0xcc / 255} ${0x15 / 255} rg`
    expect(second).toContain(`${600 / PAGE_UNITS} 0 0 ${600 / PAGE_UNITS} 0 800 cm`)
    expect(second).toMatch(/\/GS-?\d+ gs/)
    expect(second.indexOf(yellow)).toBeGreaterThan(-1)
    expect(second.indexOf(yellow)).toBeLessThan(second.indexOf(red))
    const document = await PDFDocument.load(bytes)
    expect(document.getPageCount()).toBe(2)
  })
})

/** Exports `strokes` on a page whose crop box is [50, 40, 650, 840] in a media box of [0, 0, 700, 900]. */
async function exportOnCroppedPage(rotation: number, strokes: StrokeData[]) {
  const document = await PDFDocument.create()
  const original = document.addPage([700, 900])
  original.setCropBox(50, 40, 600, 800)
  original.setRotation(degrees(rotation))
  const bytes = await annotatedPdfBytes(await document.save(), strokes)
  const page = (await PDFDocument.load(bytes)).getPages()[0]!
  return { page, matrix: pageUnitsMatrix(original), content: await pageContent(bytes, 0) }
}

/** Points on the drawn outlines in PDF user space, when the page content is drawn with `matrix`. */
function drawnPoints(content: string, [a, b, c, d, e, f]: number[]): [number, number][] {
  return [...content.matchAll(/^(.+) [mc]$/gm)].map((match) => {
    // drawSvgPath flips y by its own matrix.
    const [x, y] = match[1]!.split(" ").slice(-2).map(Number) as [number, number]
    return [a! * x - c! * y + e!, b! * x - d! * y + f!]
  })
}

const edges = ({ x, y, width, height }: { x: number; y: number; width: number; height: number }) => [x, y, x + width, y + height]

describe("margin ink", () => {
  // Left of the displayed page, vertically within it.
  const pen = stroke(1, { points: [[-300, 100, 0.5], [-250, 120, 0.5], [-200, 100, 0.5], [-150, 120, 0.5]] })
  const highlight = stroke(1, { id: "h", highlight: true, width: 16, points: [[-100, 200, 0.5], [-50, 200, 0.5], [0, 200, 0.5], [50, 200, 0.5]] })
  const CROP = [50, 40, 650, 840]

  // The displayed left is another edge of the PDF's box per rotation: index into [left, bottom, right, top].
  it.each([[0, 0], [90, 1], [180, 2], [270, 3]])("enlarges only the inked edge at rotation %i, ink staying in place", async (rotation, inkedEdge) => {
    const { page, matrix, content } = await exportOnCroppedPage(rotation, [pen, highlight])

    const pageMatrices = [...content.matchAll(/^(.+) cm$/gm)].map((match) => match[1]!).filter((numbers) => numbers.startsWith(matrix.slice(0, 4).join(" ")))
    expect(pageMatrices).toEqual([matrix.join(" "), matrix.join(" ")])

    const points = drawnPoints(content, matrix)
    const crop = edges(page.getCropBox())
    const media = edges(page.getMediaBox())
    const axis = inkedEdge % 2
    const inkEdge = (inkedEdge < 2 ? Math.min : Math.max)(...points.map((point) => point[axis]!))
    expect(Math.abs(inkEdge - CROP[inkedEdge]!)).toBeGreaterThan(200)
    // Within a tenth of a point: the outline bulges slightly between its points.
    expect(Math.abs(crop[inkedEdge]! - inkEdge)).toBeLessThan(0.1)
    expect(crop.filter((_, edge) => edge !== inkedEdge)).toEqual(CROP.filter((_, edge) => edge !== inkedEdge))
    for (const [x, y] of points) {
      expect(x >= crop[0]! && y >= crop[1]! && x <= crop[2]! && y <= crop[3]!).toBe(true)
    }
    expect(media[0]! <= crop[0]! && media[1]! <= crop[1]! && media[2]! >= crop[2]! && media[3]! >= crop[3]!).toBe(true)
  })

  it("counts the stroke's width: a pen line inside the page whose edge reaches out", async () => {
    const { page } = await exportOnCroppedPage(0, [stroke(1, { width: 20, points: [[2, 100, 0.5], [2, 150, 0.5], [2, 200, 0.5]] })])
    expect(page.getCropBox().x).toBeLessThan(50)
  })

  it.each([0, 90])("keeps the boxes of a page with ink only inside at rotation %i", async (rotation) => {
    const { page } = await exportOnCroppedPage(rotation, [stroke(1), stroke(1, { id: "h", highlight: true })])
    expect(edges(page.getCropBox())).toEqual(CROP)
    expect(edges(page.getMediaBox())).toEqual([0, 0, 700, 900])
  })
})

describe("pageUnitsMatrix", () => {
  it("maps the displayed page's top left for every rotation", async () => {
    const document = await PDFDocument.create()
    const page = document.addPage([600, 800])
    const at = (x: number, y: number) => {
      const [a, b, c, d, e, f] = pageUnitsMatrix(page)
      // drawSvgPath flips y: a page-unit point (x, y) arrives as (x, -y).
      return [a * x + c * -y + e, b * x + d * -y + f].map((value) => Math.round(value))
    }
    expect(at(0, 0)).toEqual([0, 800])
    expect(at(PAGE_UNITS, 0)).toEqual([600, 800])
    page.setRotation(degrees(90))
    // Displayed 800 wide: its top left is the PDF's bottom left, its top right the PDF's top left.
    expect(at(0, 0)).toEqual([0, 0])
    expect(at(PAGE_UNITS, 0)).toEqual([0, 800])
    page.setRotation(degrees(180))
    expect(at(0, 0)).toEqual([600, 0])
    page.setRotation(degrees(270))
    expect(at(0, 0)).toEqual([600, 800])
    expect(at(PAGE_UNITS, 0)).toEqual([600, 0])
  })
})

it("names the download after the PDF", () => {
  expect(annotatedFileName("notes/Paper.PDF")).toBe("Paper-annotated.pdf")
  expect(annotatedFileName("scan")).toBe("scan-annotated.pdf")
})

it("turns the smooth quadratic outline into the same curves as exact cubics", () => {
  // Q control (3,0) to (3,3), then T reflects the control about (3,3): (3,6), to (6,6).
  expect(cubicPath("M0,0 Q3,0 3,3 T6,6 Z")).toBe("M0,0 C2.00,0.00 3.00,1.00 3,3 C3.00,5.00 4.00,6.00 6,6 Z")
  expect(cubicPath("")).toBe("")
})
