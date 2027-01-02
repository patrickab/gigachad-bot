// The one zoom of the scrolling PDF viewer, by buttons, Ctrl/Cmd + wheel, trackpad pinch and two fingers, keeping the zoomed spot in place.
// While it changes, the drawn pages only stretch: they are laid out anew once it rests, so a long document zooms smoothly.
"use client"

import { useCallback, useLayoutEffect, useRef, useState, type RefObject } from "react"
import { useDebouncedValue } from "@/hooks/useDebouncedValue"
import { useTwoFingerGesture } from "@/hooks/useTwoFingerGesture"
import { useWheelGestures } from "@/hooks/useWheelGestures"
import { RENDER_WIDTH, scrollTopAfterWidthChange } from "./pdfLayout"

export const MIN_ZOOM = 1
const MAX_ZOOM = 2.5
const ZOOM_STEP = 0.25
const ZOOM_SETTLE_MS = 150

type Point = { x: number; y: number }

export interface PdfZoom {
  zoom: number
  maxZoom: number
  /** Zooms around `point`, relative to the scroller on screen, by default its center. */
  zoomAt: (nextZoom: number, point?: Point) => void
  /** 1 zooms in, -1 out. */
  step: (direction: 1 | -1) => void
  /** The zoom the pages are laid out at; they are to be stretched by `stretch` on top of it. */
  settledZoom: number
  stretch: number
}

/** A wheel that does not zoom scrolls natively. */
function leavePanToScroller() {}

/** Zoom of the pages in `pagesRef`, which scroll in `scrollRef` and are `renderWidth` px wide at zoom 1. */
export function usePdfZoom({ scrollRef, pagesRef, pageAspects, renderWidth }: {
  scrollRef: RefObject<HTMLDivElement | null>
  /** The box of all pages at their stretched size. */
  pagesRef: RefObject<HTMLDivElement | null>
  pageAspects: number[] | null
  renderWidth: number
}): PdfZoom {
  const [zoom, setZoom] = useState(MIN_ZOOM)
  const settledZoom = useDebouncedValue(zoom, ZOOM_SETTLE_MS)
  const stretch = zoom / settledZoom
  const zoomRef = useRef(MIN_ZOOM)
  const shownRef = useRef({ settledZoom, stretch })
  // `spot` of the unstretched pages stays at `at` of the scroller's box
  const pinRef = useRef<{ spot: Point; at: Point } | null>(null)
  // A narrow screen zooms further, up to the full page width
  const maxZoom = Math.max(MAX_ZOOM, RENDER_WIDTH / renderWidth)

  const zoomAt = useCallback((nextZoom: number, point?: Point) => {
    const scroller = scrollRef.current
    if (!scroller) return
    const clamped = Math.min(maxZoom, Math.max(MIN_ZOOM, nextZoom))
    if (clamped === zoomRef.current) return
    zoomRef.current = clamped
    setZoom(clamped)

    const pages = pagesRef.current
    if (!pages) return
    // Not 1 in a drawing canvas, which scales the viewer
    const screenScale = scroller.getBoundingClientRect().width / scroller.offsetWidth || 1
    const at = point
      ? { x: point.x / screenScale, y: point.y / screenScale }
      : { x: scroller.offsetWidth / 2, y: scroller.offsetHeight / 2 }
    const origin = pagesOrigin(scroller, pages)
    pinRef.current = {
      at,
      spot: {
        x: (scroller.scrollLeft + at.x - origin.x) / shownRef.current.stretch,
        y: (scroller.scrollTop + at.y - origin.y) / shownRef.current.stretch,
      },
    }
  }, [scrollRef, pagesRef, maxZoom])

  const step = useCallback((direction: 1 | -1) => zoomAt(zoomRef.current + direction * ZOOM_STEP), [zoomAt])

  const zoomBy = useCallback((factor: number, point: Point) => zoomAt(zoomRef.current * factor, point), [zoomAt])
  useWheelGestures(scrollRef, { isZoomOnly: true, onPan: leavePanToScroller, onZoom: zoomBy })
  useTwoFingerGesture(scrollRef, {
    begin: () => zoomRef.current,
    update: (startZoom, { ratio, cx, cy }) => zoomAt(startZoom * ratio, { x: cx, y: cy }),
  })

  useLayoutEffect(() => {
    const previous = shownRef.current
    shownRef.current = { settledZoom, stretch }
    const scroller = scrollRef.current
    const pages = pagesRef.current
    const pin = pinRef.current
    const isLaidOutAnew = previous.settledZoom !== settledZoom
    if (!scroller || !pages || !pin || (!isLaidOutAnew && previous.stretch === stretch)) return

    const origin = pagesOrigin(scroller, pages)
    if (!isLaidOutAnew) {
      scroller.scrollLeft = pin.spot.x * stretch + origin.x - pin.at.x
      scroller.scrollTop = pin.spot.y * stretch + origin.y - pin.at.y
      return
    }
    // The pages keep the width they were stretched to, but the gaps between them shrink back.
    // Read from the scroller, as the user may have scrolled since the last zoom
    if (!pageAspects) return
    const spotBefore = (scroller.scrollTop + pin.at.y - origin.y) / previous.stretch
    const spot = scrollTopAfterWidthChange(spotBefore, pageAspects, Math.round(renderWidth * previous.settledZoom), Math.round(renderWidth * settledZoom))
    scroller.scrollTop = spot * stretch + origin.y - pin.at.y
  }, [settledZoom, stretch, scrollRef, pagesRef, pageAspects, renderWidth])

  return { zoom, maxZoom, zoomAt, step, settledZoom, stretch }
}

/** Where the pages start in the scroller's content. Both share an offset parent, and offsets carry no CSS scale. */
function pagesOrigin(scroller: HTMLElement, pages: HTMLElement): Point {
  return { x: pages.offsetLeft - scroller.offsetLeft, y: pages.offsetTop - scroller.offsetTop }
}
