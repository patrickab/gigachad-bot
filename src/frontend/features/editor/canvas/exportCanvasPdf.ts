// Stores a canvas's pages as a PDF in its project. No UI calls it: the user wants it kept for a new place.
import { A4_ASPECT, type CanvasDocument } from "@/lib/domain/canvasDocument"
import { imageFrameEmbeds } from "@/lib/canvasRender"
import { DEVICE_SETTINGS, readDeviceSetting } from "@/lib/settings/deviceSettings"
import { writeBinaryDocument } from "@/lib/client"
import { renderPageToPng } from "@/lib/canvasExport"

const A4_POINTS = { width: 595.28, height: 841.89 }

export async function exportCanvasPdf(canvasDocument: CanvasDocument, slug: string, filename: string): Promise<void> {
  const pages = canvasDocument.frames.filter((f) => f.kind === "page")
  if (pages.length === 0) return
  const { PDFDocument } = await import("pdf-lib") // heavy, so loaded on demand
  const imgs = imageFrameEmbeds(canvasDocument.frames)
  const pdfDoc = await PDFDocument.create()
  for (const page of pages) {
    const pngBytes = await renderPageToPng(canvasDocument.strokes, page.x, page.y, page.width, page.width * A4_ASPECT, imgs, canvasDocument.texts, [], { ...canvasDocument, look: readDeviceSetting(DEVICE_SETTINGS.drawingLook) })
    const img = await pdfDoc.embedPng(pngBytes)
    const pdfPage = pdfDoc.addPage([A4_POINTS.width, A4_POINTS.height])
    pdfPage.drawImage(img, { x: 0, y: 0, ...A4_POINTS })
  }
  const pdfBytes = await pdfDoc.save()
  const pdfName = filename.replace(/\.canvas$/, ".pdf")
  await writeBinaryDocument(slug, pdfName, new Blob([pdfBytes.buffer as ArrayBuffer], { type: "application/pdf" }))
}
