// One page of the scrolling PDF viewer: its box, its drawing and the picture that stands in while it is not drawn.
"use client"

import { memo, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from "react"
import { Page } from "react-pdf"
import { mapCanvasToDevicePixels, releaseCanvas, renderPlaceholder, showPlaceholder, type RenderTask } from "./pdfCanvas"
import { PAGE_GAP, type PdfDocument, type PdfPage } from "./pdfLayout"
import { collectImageRects, collectLinkRects, showInside, showOutside, type PageRegions } from "./pdfPageRegions"

/** PDF annotation flags that keep an annotation off screen: Hidden and NoView. */
const UNSHOWN_ANNOTATION_FLAGS = 2 | 32

/** Removes, in place, hidden annotations, which pdf.js draws anyway, and Text notes, whose icons the app does not serve. */
export function dropUnshownAnnotations(annotations: { subtype?: string; annotationFlags?: number }[]): void {
  // react-pdf draws the very array it hands to `onGetAnnotationsSuccess`, so pruning it there keeps them off the page
  for (let index = annotations.length - 1; index >= 0; index--) {
    const { subtype, annotationFlags = 0 } = annotations[index]
    if (subtype === "Text" || (annotationFlags & UNSHOWN_ANNOTATION_FLAGS) !== 0) annotations.splice(index, 1)
  }
}

/** One page's box at its final size. An earlier or low-res picture covers it while it has no sharp drawing. */
export const PdfPageSlot = memo(function PdfPageSlot({
  pageNumber,
  width,
  height,
  rasterWidth,
  devicePixelRatio,
  mounted,
  keep,
  rendersPlaceholder,
  pdf,
  onPlaceholderChange,
  registerSlot,
  renderPageOverlay,
  onRenderSettled,
}: {
  pageNumber: number
  width: number
  height: number
  /** Width the page is drawn at, scaled to `width` on screen. */
  rasterWidth: number
  devicePixelRatio: number
  /** Draw the page sharply. */
  mounted: boolean
  /** Hold a low-res picture while not `mounted`. */
  keep: boolean
  /** Draw that picture now if there is none. */
  rendersPlaceholder: boolean
  pdf: PdfDocument
  /** `settled`: the low-res picture exists, or drawing it failed. */
  onPlaceholderChange: (pageNumber: number, settled: boolean) => void
  registerSlot: (pageNumber: number, slot: HTMLDivElement | null) => void
  renderPageOverlay?: (page: number, pageWidth: number) => ReactNode
  /** Called each time the page finished drawing, or failed to. */
  onRenderSettled?: (pageNumber: number) => void
}) {
  const [regions, setRegions] = useState<PageRegions | null>(null)
  const [drawn, setDrawn] = useState(false)
  const [placeholder, setPlaceholder] = useState(false)
  if (!mounted && drawn) setDrawn(false)
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const drawnCanvasRef = useRef<HTMLCanvasElement | null>(null)
  const backupRef = useRef<HTMLCanvasElement>(null)
  const regionsRequestedRef = useRef(false)
  // A GPU reset clears the canvas: once the browser gives it back, a new key draws the page again
  const [restored, setRestored] = useState(0)
  useEffect(() => {
    const canvas = canvasRef.current
    if (!drawn || !canvas) return
    const redraw = () => setRestored((count) => count + 1)
    canvas.addEventListener("contextrestored", redraw)
    return () => canvas.removeEventListener("contextrestored", redraw)
  }, [drawn, restored])

  const slotRef = useCallback((slot: HTMLDivElement | null) => registerSlot(pageNumber, slot), [registerSlot, pageNumber])

  const publishPlaceholder = useCallback((hasBitmap: boolean, settled = hasBitmap) => {
    setPlaceholder(hasBitmap)
    onPlaceholderChange(pageNumber, settled)
  }, [onPlaceholderChange, pageNumber])

  // A layout effect, as react-pdf's passive effects clear the canvas right after
  useLayoutEffect(() => {
    const drawnCanvas = drawnCanvasRef.current
    const backup = backupRef.current
    drawnCanvasRef.current = null
    // A backup still showing is from an earlier, unfinished redraw
    if (!drawnCanvas?.width || !backup || backup.width) return
    backup.width = drawnCanvas.width
    backup.height = drawnCanvas.height
    backup.getContext("2d")?.drawImage(drawnCanvas, 0, 0)
    backup.style.display = ""
  }, [rasterWidth, devicePixelRatio])

  // The canvas just left the page and still holds its bitmap
  useLayoutEffect(() => {
    if (mounted) return
    const drawnCanvas = drawnCanvasRef.current
    const backup = backupRef.current
    drawnCanvasRef.current = null
    if (!keep) releaseCanvas(backup)
    else if (drawnCanvas?.width && backup) showPlaceholder(backup, drawnCanvas)
    publishPlaceholder(!!backup?.width)
  }, [mounted, keep, publishPlaceholder])

  useEffect(() => {
    const backup = backupRef.current
    if (!rendersPlaceholder || mounted || !backup) return
    let cancelled = false
    let task: RenderTask | null = null
    renderPlaceholder(pdf, pageNumber, (renderTask) => { task = renderTask })
      .then((scratch) => {
        if (cancelled) return
        showPlaceholder(backup, scratch)
        publishPlaceholder(true)
      })
      .catch(() => {
        // Settled without a picture, else the page would be tried again forever
        if (!cancelled) publishPlaceholder(false, true)
      })
    return () => {
      cancelled = true
      task?.cancel()
    }
  }, [rendersPlaceholder, mounted, pdf, pageNumber, publishPlaceholder])

  const onRenderSuccess = useCallback(() => {
    mapCanvasToDevicePixels(canvasRef.current, devicePixelRatio)
    drawnCanvasRef.current = canvasRef.current
    releaseCanvas(backupRef.current)
    publishPlaceholder(false)
    setDrawn(true)
    onRenderSettled?.(pageNumber)
  }, [devicePixelRatio, publishPlaceholder, onRenderSettled, pageNumber])

  const onRenderFailed = useCallback(() => onRenderSettled?.(pageNumber), [onRenderSettled, pageNumber])

  const [pagePoints, setPagePoints] = useState<number>()
  const collectRegions = useCallback((page: PdfPage) => {
    setPagePoints(page.getViewport({ scale: 1 }).width)
    if (regionsRequestedRef.current) return
    regionsRequestedRef.current = true
    Promise.all([collectImageRects(page), collectLinkRects(page)])
      .then(([images, links]) => setRegions({ images, links }))
      .catch(() => { /* page without regions keeps plain layers */ })
  }, [])

  // None over a blank canvas, where they would show as light boxes
  const masks = useMemo(() => {
    if (!drawn && !placeholder) return null
    const images = regions?.images ?? []
    const links = regions?.links ?? []
    return { tint: showOutside(images), ink: showOutside([...images, ...links]), link: showInside(links) }
  }, [drawn, placeholder, regions])

  const scale = width / rasterWidth
  return (
    <div
      ref={slotRef}
      className="pdf-page relative"
      style={{ width, height, marginBottom: PAGE_GAP }}
      data-page-number={pageNumber}
      data-page-points={pagePoints}
    >
      <div className="pdf-page-surface">
        {mounted && (
          <div style={{ width: rasterWidth, transformOrigin: "0 0", transform: scale === 1 ? undefined : `scale(${scale})` }}>
            <Page
              key={restored}
              pageNumber={pageNumber}
              width={rasterWidth}
              devicePixelRatio={devicePixelRatio}
              canvasRef={canvasRef}
              loading={null}
              onLoadSuccess={collectRegions}
              onLoadError={onRenderFailed}
              onRenderSuccess={onRenderSuccess}
              onRenderError={onRenderFailed}
              renderTextLayer
              onGetAnnotationsSuccess={dropUnshownAnnotations}
            />
          </div>
        )}
        <canvas ref={backupRef} width={0} height={0} aria-hidden className="pdf-page-backup absolute inset-0 h-full w-full pointer-events-none" style={{ display: "none" }} />
        <div className="pdf-page-tint absolute inset-0 pointer-events-none" style={masks?.tint} />
        <div className="pdf-page-ink absolute inset-0 pointer-events-none" style={masks?.ink} />
        <div className="pdf-page-link absolute inset-0 pointer-events-none" style={masks?.link ?? { display: "none" }} />
        {drawn && regions?.images.map((r, k) => (
          <div
            key={k}
            className="pdf-image-mask absolute pointer-events-none"
            style={{ left: `${r.left * 100}%`, top: `${r.top * 100}%`, width: `${r.width * 100}%`, height: `${r.height * 100}%` }}
          />
        ))}
      </div>
      {renderPageOverlay?.(pageNumber, width)}
    </div>
  )
})
