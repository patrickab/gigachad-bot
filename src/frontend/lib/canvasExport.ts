// Renders canvas content (ink, highlights, diagrams, text, images) to PNG or JPEG.
import { fetchBytes } from "@/lib/client"
import { DIAGRAM_COLORS_ON_WHITE, diagramFontSize, diagramTextMeasure, drawnConnection, drawnShape, labelGap, layoutShapeText, resolvedFont, wrapText, type DrawnPath } from "@/lib/diagramDrawing"
import type { CanvasConnection, CanvasShape } from "@/lib/domain/canvasDocument"
import { connectionEnds, connectionLine, type ConnectionLine, type DiagramLook } from "@/lib/domain/diagramGeometry"
import type { Rect } from "@/lib/domain/edgeRouting"
import { HIGHLIGHT_OPACITY, pointsBounds, strokePath, type StrokeData } from "@/lib/drawing"

/** An image to fetch and draw at canvas position (x, y), `width` wide; its height follows the source image. */
export interface EmbedRect {
  url: string
  x: number
  y: number
  width: number
}

interface TextData {
  x: number
  y: number
  width: number
  height: number
  text: string
  color: string
  size: number
}

/** The shapes and connections to draw, and how. */
export interface DiagramData {
  shapes: readonly CanvasShape[]
  connections: readonly CanvasConnection[]
  look: DiagramLook
}

const TEXT_ON_WHITE = "#1c1917"
const EVERYWHERE = [-1e6, -1e6, 2e6, 2e6] as const

function drawPaths(ctx: CanvasRenderingContext2D, paths: readonly DrawnPath[], hue: string, paper: string) {
  for (const { d, fill, strokeWidth, opacity = 1, dash = [] } of paths) {
    const path = new Path2D(d)
    ctx.globalAlpha = opacity
    if (fill) {
      ctx.fillStyle = fill === "paper" ? paper : hue
      ctx.fill(path)
    }
    if (strokeWidth) {
      ctx.strokeStyle = hue
      ctx.lineWidth = strokeWidth
      ctx.setLineDash(dash)
      ctx.stroke(path)
    }
  }
  ctx.globalAlpha = 1
  ctx.setLineDash([])
}

/** A connection's line, and the gap its label leaves in it. */
interface PlacedConnection {
  connection: CanvasConnection
  line: ConnectionLine
  labelBox: Rect | null
}

interface PlacedDiagram {
  shapes: readonly CanvasShape[]
  connections: PlacedConnection[]
  look: DiagramLook
  measure: (text: string) => number
}

/** Waits for the fonts, as the labels are measured. */
async function placeDiagram({ shapes, connections, look }: DiagramData): Promise<PlacedDiagram> {
  if (shapes.length > 0) await document.fonts.ready
  const measure = diagramTextMeasure(look)
  const ends = connectionEnds(shapes, connections)
  const placedConnections = connections.flatMap((connection) => {
    const both = ends.get(connection.id)
    if (!both) return []
    const line = connectionLine(both)
    return [{ connection, line, labelBox: connection.label ? labelGap(connection.label, line.labelPoint, look, measure) : null }]
  })
  return { shapes, connections: placedConnections, look, measure }
}

function drawDiagram(ctx: CanvasRenderingContext2D, { shapes, connections, look, measure }: PlacedDiagram, offsetX: number, offsetY: number, paper: string) {
  ctx.save()
  ctx.translate(-offsetX, -offsetY)
  ctx.lineCap = "round"
  ctx.lineJoin = "round"
  ctx.textAlign = "center"
  ctx.textBaseline = "middle"
  for (const { connection, line, labelBox } of connections) {
    ctx.save()
    if (labelBox) {
      const outsideLabel = new Path2D()
      outsideLabel.rect(...EVERYWHERE)
      outsideLabel.rect(labelBox.x, labelBox.y, labelBox.width, labelBox.height)
      ctx.clip(outsideLabel, "evenodd")
    }
    drawPaths(ctx, drawnConnection(line, !!connection.dashed), DIAGRAM_COLORS_ON_WHITE[connection.color], paper)
    ctx.restore()
    if (!connection.label) continue
    ctx.font = resolvedFont(look, diagramFontSize(look) - 1)
    ctx.fillStyle = TEXT_ON_WHITE
    ctx.fillText(connection.label, line.labelPoint.x, line.labelPoint.y)
  }
  for (const shape of shapes) {
    drawPaths(ctx, drawnShape(shape, look), DIAGRAM_COLORS_ON_WHITE[shape.color], paper)
    const { lines, lineHeight } = layoutShapeText(shape, look, measure)
    ctx.font = resolvedFont(look)
    ctx.fillStyle = TEXT_ON_WHITE
    lines.forEach((line, index) => {
      ctx.fillText(line, shape.x + shape.width / 2, shape.y + shape.height / 2 + (index - (lines.length - 1) / 2) * lineHeight)
    })
  }
  ctx.restore()
}

// Shares of the font size
const TEXT_LINE_HEIGHT = 1.2
const TEXT_BASELINE = 0.85

function drawTexts(ctx: CanvasRenderingContext2D, texts: TextData[], offsetX: number, offsetY: number) {
  if (texts.length === 0) return
  for (const t of texts) {
    const bx = t.x - offsetX
    const by = t.y - offsetY
    ctx.save()
    ctx.beginPath()
    ctx.rect(bx, by, t.width, t.height)
    ctx.clip()
    ctx.font = resolvedFont("sketch", t.size)
    ctx.fillStyle = t.color
    const lineHeight = t.size * TEXT_LINE_HEIGHT
    const lines = wrapText(t.text, t.width, (text) => ctx.measureText(text).width)
    lines.forEach((line, i) => {
      ctx.fillText(line, bx, by + t.size * TEXT_BASELINE + i * lineHeight)
    })
    ctx.restore()
  }
}

// Fetched: a crossOrigin `new Image()` fails on the browser's cached copy of a load without CORS
async function loadImage(url: string): Promise<ImageBitmap> {
  return createImageBitmap(await fetchBytes(url))
}

interface LoadedEmbed {
  x: number
  y: number
  width: number
  aspect: number
  image: CanvasImageSource
}

/** An already decoded image, such as a rendered PDF page, drawn `width` wide and `width * aspect` high. */
export interface CanvasEmbedRect {
  image: CanvasImageSource
  x: number
  y: number
  width: number
  aspect: number
}
async function loadEmbeds(images: EmbedRect[]): Promise<LoadedEmbed[]> {
  const loaded: Array<LoadedEmbed | null> = await Promise.all(images.map(async (embed): Promise<LoadedEmbed | null> => {
    try {
      const image = await loadImage(embed.url)
      return { ...embed, image, aspect: image.height / image.width }
    } catch (err) {
      console.warn("canvas export: skipping image", embed.url, err)
      return null
    }
  }))
  return loaded.filter((embed): embed is LoadedEmbed => embed !== null)
}

async function drawCanvas(
  strokes: StrokeData[],
  images: LoadedEmbed[],
  w: number,
  h: number,
  offsetX: number,
  offsetY: number,
  bg: string,
  texts: TextData[] = [],
  diagram?: PlacedDiagram,
): Promise<HTMLCanvasElement> {
  const dpr = 2
  const canvas = document.createElement("canvas")
  canvas.width = w * dpr
  canvas.height = h * dpr
  const ctx = canvas.getContext("2d")
  if (!ctx) throw new Error("No canvas context")
  ctx.scale(dpr, dpr)
  ctx.fillStyle = bg
  ctx.fillRect(0, 0, w, h)
  for (const embed of images) {
    const dx = embed.x - offsetX
    const dy = embed.y - offsetY
    const dh = embed.width * embed.aspect
    ctx.drawImage(embed.image, dx, dy, embed.width, dh)
  }
  if (diagram) drawDiagram(ctx, diagram, offsetX, offsetY, bg)
  // One translucent layer, so that overlapping highlights don't stack darker
  const highlights = strokes.filter((stroke) => stroke.highlight)
  if (highlights.length > 0) {
    const layer = document.createElement("canvas")
    layer.width = canvas.width
    layer.height = canvas.height
    const layerContext = layer.getContext("2d")
    if (layerContext) {
      layerContext.scale(dpr, dpr)
      fillStrokes(layerContext, highlights, offsetX, offsetY)
      ctx.save()
      ctx.setTransform(1, 0, 0, 1, 0, 0)
      ctx.globalAlpha = HIGHLIGHT_OPACITY
      ctx.globalCompositeOperation = "multiply"
      ctx.drawImage(layer, 0, 0)
      ctx.restore()
    }
  }
  fillStrokes(ctx, strokes.filter((stroke) => !stroke.highlight), offsetX, offsetY)
  if (texts.length > 0) await document.fonts.ready
  drawTexts(ctx, texts, offsetX, offsetY)
  return canvas
}

function fillStrokes(ctx: CanvasRenderingContext2D, strokes: StrokeData[], offsetX: number, offsetY: number) {
  ctx.save()
  ctx.translate(-offsetX, -offsetY)
  for (const stroke of strokes) {
    const d = strokePath(stroke)
    if (!d) continue
    ctx.fillStyle = stroke.color
    ctx.fill(new Path2D(d))
  }
  ctx.restore()
}

function canvasToBlob(canvas: HTMLCanvasElement, type: string, quality?: number): Promise<Blob> {
  return new Promise((resolve, reject) =>
    canvas.toBlob((b) => (b ? resolve(b) : reject(new Error("Failed to create blob"))), type, quality),
  )
}

/** A page region as PNG on white; an image that cannot be fetched is left out. */
export async function renderPageToPng(
  strokes: StrokeData[],
  pageX: number,
  pageY: number,
  pageW: number,
  pageH: number,
  images: EmbedRect[] = [],
  texts: TextData[] = [],
  canvasImages: CanvasEmbedRect[] = [],
  diagram?: DiagramData,
): Promise<Uint8Array> {
  const loadedImages = [...await loadEmbeds(images), ...canvasImages]
  const canvas = await drawCanvas(strokes, loadedImages, pageW, pageH, pageX, pageY, "#ffffff", texts, diagram && await placeDiagram(diagram))
  const blob = await canvasToBlob(canvas, "image/png")
  return new Uint8Array(await blob.arrayBuffer())
}

function* contentPoints(strokes: StrokeData[], images: LoadedEmbed[], boxes: readonly { x: number; y: number; width: number; height: number }[]): Generator<readonly number[]> {
  for (const stroke of strokes) yield* stroke.points
  for (const img of images) {
    yield [img.x, img.y]
    yield [img.x + img.width, img.y + img.width * img.aspect]
  }
  for (const box of boxes) {
    yield [box.x, box.y]
    yield [box.x + box.width, box.y + box.height]
  }
}

/** JPEG on white, cropped to the content plus `padding`; rejects when there is nothing to render. */
export async function renderCanvasToJpeg(strokes: StrokeData[], padding = 20, images: EmbedRect[] = [], texts: TextData[] = [], diagram?: DiagramData): Promise<Blob> {
  const loadedImages = await loadEmbeds(images)
  const placedDiagram = diagram && await placeDiagram(diagram)
  const labelBoxes = placedDiagram?.connections.flatMap(({ labelBox }) => labelBox ?? []) ?? []
  const bounds = pointsBounds(contentPoints(strokes, loadedImages, [...texts, ...(placedDiagram?.shapes ?? []), ...labelBoxes]))
  if (!bounds) return Promise.reject(new Error("Nothing to render"))
  const w = bounds.maxX - bounds.minX + padding * 2
  const h = bounds.maxY - bounds.minY + padding * 2
  const canvas = await drawCanvas(strokes, loadedImages, w, h, bounds.minX - padding, bounds.minY - padding, "#ffffff", texts, placedDiagram)
  return canvasToBlob(canvas, "image/jpeg", 0.92)
}

export async function renderStrokesToJpeg(
  strokes: StrokeData[],
  width: number,
  height: number,
  bgColor: string,
): Promise<Blob> {
  return canvasToBlob(await drawCanvas(strokes, [], width, height, 0, 0, bgColor), "image/jpeg", 0.9)
}
