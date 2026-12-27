// The phone's view of a PDF file (contract mobile-ui): the shared pdf.js viewer at phone width, zoomed by pinch or by
// 44 px buttons, since the viewer's own zoom controls only appear on mouse hover.
// - Zoom widens the frame the viewer lays out in, so pages re-render sharp at the new width; the frame scrolls
//   horizontally, the viewer itself scrolls vertically
// - While a pinch runs, the frame is CSS-scaled for feedback; the width follows once the zoom rests, then the
//   horizontal scroll keeps the pinch centre in place (the viewer keeps the top edge's spot itself)
// - Zoom stops where pages reach the viewer's largest render width, beyond that a wider frame would only add margin
// - Used by `/m/file` for a canvas's PDF window and by `/m/document` for a workbench PDF, whose every build has a new path:
//   under the same `documentKey` the viewer swaps the new PDF in and keeps page and zoom
"use client"

import { useLayoutEffect, useRef, useState } from "react"
import { Minus, Plus } from "lucide-react"
import { fileViewerRawUrl } from "@/lib/client"
import { useDebouncedValue } from "@/hooks/useDebouncedValue"
import { useElementSize } from "@/hooks/useElementSize"
import { useTwoFingerGesture } from "@/hooks/useTwoFingerGesture"
import { LazyPdfViewer } from "@/components/content/LazyPdfViewer"
import { useFilePainted } from "../ui"
import { PAGE_SIDE_GAP, RENDER_WIDTH } from "@/components/content/pdf/pdfLayout"
import { ViewControlButton, ViewControls } from "./ViewControls"

const MIN_ZOOM = 1
const ZOOM_STEP = 0.5
const ZOOM_SETTLE_MS = 150
const WIDEST_FRAME_PX = RENDER_WIDTH + 2 * PAGE_SIDE_GAP

/** A PDF at phone width with pinch and button zoom. `documentKey` names the document when its `path` changes with its content. */
export function PdfFileView({ path, documentKey = path }: { path: string; documentKey?: string }) {
  const frameHostRef = useRef<HTMLDivElement>(null)
  const { width: hostWidth } = useElementSize(frameHostRef)
  const maxZoom = hostWidth > 0 ? Math.max(MIN_ZOOM, WIDEST_FRAME_PX / hostWidth) : MIN_ZOOM
  const [zoom, setZoom] = useState(MIN_ZOOM)
  // The spot that stays put while zooming (the pinch centre, else the middle): px from the host's left edge, and from the frame's
  const [anchor, setAnchor] = useState({ hostX: 0, frameX: 0 })
  const settledZoom = useDebouncedValue(zoom, ZOOM_SETTLE_MS)
  const [hasDrawnPage, setDrawnPage] = useState(false)
  useFilePainted(hasDrawnPage)

  const zoomTo = (nextZoom: number, hostX: number) => {
    const scrollLeft = frameHostRef.current?.scrollLeft ?? 0
    setAnchor({ hostX, frameX: scrollLeft + hostX })
    setZoom(Math.min(maxZoom, Math.max(MIN_ZOOM, nextZoom)))
  }
  const stepZoom = (direction: 1 | -1) => zoomTo(zoom + direction * ZOOM_STEP, hostWidth / 2)

  useTwoFingerGesture(frameHostRef, {
    begin: () => zoom,
    update: (startZoom, frame) => zoomTo(startZoom * frame.ratio, frame.cx),
  })

  const appliedZoomRef = useRef(settledZoom)
  useLayoutEffect(() => {
    const host = frameHostRef.current
    const ratio = settledZoom / appliedZoomRef.current
    appliedZoomRef.current = settledZoom
    if (!host || ratio === 1) return
    host.scrollLeft = anchor.frameX * ratio - anchor.hostX
  }, [settledZoom, anchor])

  const previewScale = zoom / settledZoom
  const previewOrigin = `${anchor.frameX}px 0`
  return (
    <div className="relative h-full">
      <div ref={frameHostRef} className="h-full overflow-x-auto overflow-y-hidden touch-pan-x touch-pan-y">
        <div
          className="h-full"
          style={{ width: hostWidth * settledZoom || "100%", transform: `scale(${previewScale})`, transformOrigin: previewOrigin }}
        >
          <LazyPdfViewer url={fileViewerRawUrl(path)} documentKey={documentKey} onPageRendered={() => setDrawnPage(true)} />
        </div>
      </div>
      <ViewControls>
        <ViewControlButton label="Zoom out" onClick={() => stepZoom(-1)} disabled={zoom <= MIN_ZOOM}>
          <Minus className="h-4 w-4" aria-hidden="true" />
        </ViewControlButton>
        <span className="min-w-12 text-center text-xs tabular-nums text-ink-muted">{Math.round(zoom * 100)}%</span>
        <ViewControlButton label="Zoom in" onClick={() => stepZoom(1)} disabled={zoom >= maxZoom}>
          <Plus className="h-4 w-4" aria-hidden="true" />
        </ViewControlButton>
      </ViewControls>
    </div>
  )
}
