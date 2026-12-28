// A stored canvas in a window or side panel beside the tab's surface.
"use client"

import { memo, useCallback, useState } from "react"
import { TopBarPill } from "@/components/ui/top-bar/TopBar"
import { TopBarSlot, TopBarSlotProvider } from "@/components/ui/top-bar/TopBarSlots"
import { canvasEndpoint } from "@/lib/client"
import { CollaborativeCanvasEditor } from "./CanvasEditor"

// A narrower canvas is shown as a smaller picture of one this wide
const FULL_SIZE_WIDTH_PX = 900
// Keeps the tools large enough to hit
const MIN_COMPANION_SCALE = 0.5

const TOOLS_TOP_PX = 8

export function companionScale(width: number): number {
  return Math.min(1, Math.max(MIN_COMPANION_SCALE, width / FULL_SIZE_WIDTH_PX))
}

/** Follows the width of the element that takes `ref`; a hidden element keeps its last scale. */
function useCompanionScale() {
  const [scale, setScale] = useState(1)
  const ref = useCallback((element: HTMLDivElement | null) => {
    if (!element) return
    const measure = () => { if (element.clientWidth > 0) setScale(companionScale(element.clientWidth)) }
    measure()
    if (typeof ResizeObserver === "undefined") return
    const observer = new ResizeObserver(measure)
    observer.observe(element)
    return () => observer.disconnect()
  }, [])
  return { ref, scale }
}

/** Its host puts it in a `KeyScope`. Its tools float over the drawing and shrink with it. */
export const CompanionCanvas = memo(function CompanionCanvas({ path, projectSlug }: { path: string; projectSlug: string | null }) {
  const { ref, scale } = useCompanionScale()
  return (
    // The tab's top bar belongs to the surface underneath
    <TopBarSlotProvider>
      <div ref={ref} className="group/companion relative h-full">
        {/* Only the tools are zoomed by CSS: the drawing takes the scale as its host's zoom, so the pen stays exact.
            The tools hide while an attachment fills the canvas, whose title bar would lie under them. */}
        <div data-canvas-bar style={{ zoom: scale, top: TOOLS_TOP_PX / scale }} className="pointer-events-none absolute inset-x-2 z-40 grid grid-cols-[1fr_auto_1fr] items-center gap-2 group-has-[[data-canvas-full]]/companion:hidden">
          <div className="col-start-2"><TopBarSlot name="drawing">{(slot) => <TopBarPill ref={slot} />}</TopBarSlot></div>
          <div className="flex justify-end"><TopBarSlot name="view">{(slot) => <TopBarPill ref={slot} />}</TopBarSlot></div>
        </div>
        <CollaborativeCanvasEditor endpoint={canvasEndpoint(path)} slug={projectSlug ?? ""} docPath={path} loadStateSize="panel" hostScale={scale} />
      </div>
    </TopBarSlotProvider>
  )
})
