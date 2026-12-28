// Canvas screenshots: rasterizes a canvas rectangle, hands it to the capture context and copies it as PNG.
// - Only the latest capture goes out or reports a failure
"use client"

import { useCallback, useContext, useRef, type RefObject } from "react"
import { renderPageToPng, type CanvasEmbedRect } from "@/lib/canvasExport"
import type { CanvasDocument } from "@/lib/domain/canvasDocument"
import { imageFrameEmbeds } from "@/lib/canvasRender"
import type { BeginCanvasAction } from "../canvasFailures"
import { CanvasCaptureContext } from "../LazyCanvas"

const SCREENSHOT_MIN = 4 // canvas units — smaller drags are accidents

interface CanvasScreenshotOptions {
  liveRef: { readonly current: { doc: CanvasDocument } }
  containerRef: RefObject<HTMLDivElement | null>
  screenToCanvas: (clientX: number, clientY: number) => [number, number]
  beginAction: BeginCanvasAction
}

async function copyPng(png: File): Promise<void> {
  // Browsers leave the clipboard out of pages served without TLS
  if (!("clipboard" in navigator)) throw new Error("the browser gives this page no clipboard")
  await navigator.clipboard.write([new ClipboardItem({ "image/png": png })])
}

/** Rasterizes a canvas-space rectangle, hands it to `CanvasCaptureContext` and copies it to the clipboard as PNG; only the latest capture goes out. */
export function useCanvasScreenshot({ liveRef, containerRef, screenToCanvas, beginAction }: CanvasScreenshotOptions) {
  const screenshotSequence = useRef(0)
  const onCapture = useContext(CanvasCaptureContext)

  return useCallback(async ([x0, y0]: [number, number], [x1, y1]: [number, number]) => {
    const x = Math.min(x0, x1)
    const y = Math.min(y0, y1)
    const w = Math.abs(x1 - x0)
    const h = Math.abs(y1 - y0)
    if (w < SCREENSHOT_MIN || h < SCREENSHOT_MIN) return
    const sequence = ++screenshotSequence.current
    const isLatest = () => sequence === screenshotSequence.current
    const report = beginAction("canvas")
    const { frames, strokes, texts } = liveRef.current.doc
    const images = imageFrameEmbeds(frames)
    // Rendered PDF pages are reused as already-decoded canvases.
    const pdfPages: CanvasEmbedRect[] = Array.from(
      containerRef.current?.querySelectorAll<HTMLCanvasElement>("[data-canvas-attachment] .react-pdf__Page__canvas") ?? [],
    ).flatMap((image) => {
      const rect = image.getBoundingClientRect()
      if (rect.width === 0 || rect.height === 0) return []
      const [left, top] = screenToCanvas(rect.left, rect.top)
      const [right, bottom] = screenToCanvas(rect.right, rect.bottom)
      return [{ image, x: left, y: top, width: right - left, aspect: (bottom - top) / (right - left) }]
    })
    let png: File
    try {
      const pngBytes = await renderPageToPng(strokes, x, y, w, h, images, texts, pdfPages)
      png = new File([pngBytes.buffer as ArrayBuffer], `canvas-${Date.now()}.png`, { type: "image/png" })
    } catch (cause) {
      if (isLatest()) report.failed("Could not take the screenshot", cause)
      return
    }
    if (!isLatest()) return
    onCapture?.(png)
    try {
      await copyPng(png)
      if (isLatest()) report.succeeded()
    } catch (cause) {
      const whatFailed = onCapture ? "Screenshot added to the chat, but not copied" : "Screenshot not copied"
      if (isLatest()) report.failed(whatFailed, cause)
    }
  }, [liveRef, containerRef, screenToCanvas, onCapture, beginAction])
}
