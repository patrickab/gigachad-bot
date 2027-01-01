// A stored canvas in a window or side panel beside the tab's surface.
"use client"

import { memo, useCallback, useState } from "react"
import { TopBarPill } from "@/components/ui/top-bar/TopBar"
import { TopBarSlot, TopBarSlotProvider } from "@/components/ui/top-bar/TopBarSlots"
import { canvasEndpoint } from "@/lib/client"
import { CollaborativeCanvasEditor } from "./CanvasEditor"

// A narrower canvas is shown as a smaller picture of one this wide
const FULL_SIZE_WIDTH_PX = 900
// Keeps the drawing legible
const MIN_COMPANION_SCALE = 0.5

// Leaves the top edge to the ledge, or its grip takes the presses on the tools
const TOOLS_TOP_PX = 18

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
    const observer = new ResizeObserver(measure)
    observer.observe(element)
    return () => observer.disconnect()
  }, [])
  return { ref, scale }
}

/** Its host puts it in a `KeyScope`. Its tools float over the drawing. */
export const CompanionCanvas = memo(function CompanionCanvas({ path, projectSlug }: { path: string; projectSlug: string | null }) {
  const { ref, scale } = useCompanionScale()
  const [isFilledByWindow, setIsFilledByWindow] = useState(false)
  return (
    // The tab's top bar belongs to the surface underneath
    <TopBarSlotProvider>
      <div ref={ref} className="relative h-full">
        {/* The drawing takes the scale as its host's zoom and not by CSS, so the pen stays exact.
            The tools hide while an attachment fills the canvas, whose title bar would lie under them.
            State, not `:has()`, which would restyle the whole canvas for every node inserted into it. */}
        <div data-canvas-bar hidden={isFilledByWindow} style={{ top: TOOLS_TOP_PX }} className="pointer-events-none absolute inset-x-2 z-40 grid grid-cols-[1fr_auto_1fr] items-center gap-2">
          <div className="col-start-2"><TopBarSlot name="drawing">{(slot) => <TopBarPill ref={slot} />}</TopBarSlot></div>
          <div className="flex justify-end"><TopBarSlot name="view">{(slot) => <TopBarPill ref={slot} />}</TopBarSlot></div>
        </div>
        <CollaborativeCanvasEditor endpoint={canvasEndpoint(path)} slug={projectSlug ?? ""} docPath={path} loadStateSize="panel" hostScale={scale} onWindowFillChange={setIsFilledByWindow} />
      </div>
    </TopBarSlotProvider>
  )
})
