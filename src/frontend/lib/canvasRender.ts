// Renders saved canvases to JPEG with their image frames but without their windows (`attachments`).
import { parseCanvasDoc, type CanvasFrame } from "@/lib/domain/canvasDocument"
import { renderCanvasToJpeg, type EmbedRect } from "@/lib/canvasExport"
import { fileViewerRawUrl } from "@/lib/client"

export function imageFrameEmbeds(frames: readonly CanvasFrame[]): EmbedRect[] {
  return frames
    .filter((frame) => frame.kind === "image" && frame.path)
    .map((frame) => ({ url: fileViewerRawUrl(frame.path!), x: frame.x, y: frame.y, width: frame.width }))
}

export interface CanvasPicture {
  jpeg: Blob
  isMissingWindows: boolean
}

/** Null when the canvas holds no ink, text or images. */
export async function renderCanvasTextToJpeg(text: string): Promise<CanvasPicture | null> {
  if (!text.trim()) return null
  const doc = parseCanvasDoc(text)
  const images = imageFrameEmbeds(doc.frames)
  if (!doc.strokes.length && !doc.texts.length && images.length === 0) return null
  const jpeg = await renderCanvasToJpeg(doc.strokes, 20, images, doc.texts)
  return jpeg && { jpeg, isMissingWindows: doc.attachments.length > 0 }
}
