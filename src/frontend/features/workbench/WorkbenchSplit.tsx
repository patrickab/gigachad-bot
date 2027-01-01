// The pages of a workbench: their layout and the resize handles.
"use client"

import type { PointerEvent, RefObject } from "react"
import type { PdfPageBox } from "@/components/content/PdfViewer"
import { RENDER_WIDTH } from "@/components/content/pdf/pdfLayout"
import { useElementSize } from "@/hooks/useElementSize"
import { capturePointerDrag } from "@/lib/pointer"
import { DEVICE_SETTINGS, useDeviceSetting } from "@/lib/settings/deviceSettings"

/** The rendered page in its area. `height` is the area's, for the resize handles. */
export type PaneLayout = PdfPageBox & {
  height: number
}

const MARGIN_X = 10

const MIN_PAGE_WIDTH = 320

export interface PageResize {
  max: number
  setWidth: (width: number) => void
  reset: () => void
}

/** The page layout in the area of `areaRef`. `resize` sets the page's width. */
export function usePaneLayout(areaRef: RefObject<HTMLElement | null>): { layout: PaneLayout; resize: PageResize } {
  const area = useElementSize(areaRef)
  const [stored, setWidth] = useDeviceSetting(DEVICE_SETTINGS.workbenchPageWidth)
  const chosen = stored !== null && stored >= MIN_PAGE_WIDTH ? stored : null
  const max = Math.max(0, Math.floor(area.width - 2 * MARGIN_X))
  const width = Math.floor(Math.min(max, chosen ?? RENDER_WIDTH))
  const layout = { width, top: 0, bottom: 0, height: area.height }
  const resize = { max, setWidth: (next: number) => setWidth(Math.round(next)), reset: () => setWidth(null) }
  return { layout, resize }
}

/** Strips on both edges of a single page: dragging resizes it symmetrically, a double click restores the default. */
export function PageResizeHandles({ layout, resize }: { layout: PaneLayout; resize: PageResize }) {
  const drag = (side: 1 | -1) => (event: PointerEvent<HTMLDivElement>) => {
    event.preventDefault()
    const startX = event.clientX
    const startWidth = layout.width
    capturePointerDrag(event.currentTarget, event.pointerId, {
      onMove: (moved) => resize.setWidth(Math.min(resize.max, Math.max(MIN_PAGE_WIDTH, startWidth + 2 * side * (moved.clientX - startX)))),
    })
  }
  const grip = (side: 1 | -1) => (
    <div
      role="separator"
      aria-orientation="vertical"
      aria-label="Resize page"
      onPointerDown={drag(side)}
      onDoubleClick={resize.reset}
      className={`pointer-events-auto absolute inset-y-0 z-10 w-1.5 cursor-col-resize touch-none transition-colors hover:bg-hover active:bg-hover ${side === 1 ? "right-0" : "left-0"}`}
    />
  )
  return (
    <div className="pointer-events-none absolute inset-x-0 z-10 flex justify-center" style={{ top: layout.top, height: layout.height }}>
      <div className="relative h-full overflow-hidden rounded-2xl" style={{ width: layout.width }}>
        {grip(-1)}
        {grip(1)}
      </div>
    </div>
  )
}
