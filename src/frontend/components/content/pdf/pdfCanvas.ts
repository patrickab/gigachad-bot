// Canvas helpers of the PDF viewer: sharp drawing at any screen density, and the low-res pictures of pages.
"use client"

import { useSyncExternalStore } from "react"
import type { PdfDocument, PdfPage } from "./pdfLayout"

const PLACEHOLDER_WIDTH = 480

export type RenderTask = ReturnType<PdfPage["render"]>

function subscribeDevicePixelRatio(onChange: () => void) {
  // A media query only matches the ratio it was built for, so each change needs a new one
  let query: MediaQueryList
  const listen = () => {
    query = window.matchMedia(`(resolution: ${window.devicePixelRatio}dppx)`)
    query.addEventListener("change", handleChange, { once: true })
  }
  const handleChange = () => {
    listen()
    onChange()
  }
  listen()
  return () => query.removeEventListener("change", handleChange)
}

/** Live `window.devicePixelRatio`, it changes with browser zoom and when moving between monitors. */
export function useDevicePixelRatio(): number {
  return useSyncExternalStore(subscribeDevicePixelRatio, () => window.devicePixelRatio || 1, () => 1)
}

/** Size the canvas so that every bitmap pixel lands on one device pixel. */
export function mapCanvasToDevicePixels(canvas: HTMLCanvasElement | null | undefined, devicePixelRatio: number) {
  if (!canvas) return
  // react-pdf rounds the CSS size apart from the bitmap size, which blurs at fractional ratios (1.25, 1.5)
  canvas.style.width = `${canvas.width / devicePixelRatio}px`
  canvas.style.height = `${canvas.height / devicePixelRatio}px`
}

/** Free a canvas' bitmap and hide it. */
export function releaseCanvas(canvas: HTMLCanvasElement | null) {
  if (!canvas) return
  canvas.width = 0
  canvas.height = 0
  canvas.style.display = "none"
}

/** Draw `source` into `target` scaled down to at most PLACEHOLDER_WIDTH px wide, and show it. */
export function showPlaceholder(target: HTMLCanvasElement, source: HTMLCanvasElement) {
  const scale = Math.min(1, PLACEHOLDER_WIDTH / source.width)
  target.width = Math.max(1, Math.round(source.width * scale))
  target.height = Math.max(1, Math.round(source.height * scale))
  const context = target.getContext("2d")
  if (!context) return
  context.imageSmoothingQuality = "high"
  context.drawImage(source, 0, 0, target.width, target.height)
  target.style.display = ""
}

/** Draw a page in low resolution on a canvas of its own. `onRenderTask` gets the running task for cancelling, null once it is done. */
export async function renderPlaceholder(pdf: PdfDocument, pageNumber: number, onRenderTask: (task: RenderTask | null) => void): Promise<HTMLCanvasElement> {
  const page = await pdf.getPage(pageNumber)
  const viewport = page.getViewport({ scale: PLACEHOLDER_WIDTH / page.getViewport({ scale: 1 }).width })
  const scratch = document.createElement("canvas")
  scratch.width = Math.ceil(viewport.width)
  scratch.height = Math.ceil(viewport.height)
  const task = page.render({ canvas: scratch, viewport })
  onRenderTask(task)
  await task.promise
  onRenderTask(null)
  return scratch
}
