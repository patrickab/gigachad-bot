// The PDF viewer's floating zoom buttons and light-paper toggle. They show near the mouse, and always on a touch screen.
"use client"

import { useRef, useState, type Dispatch, type RefObject, type SetStateAction } from "react"
import { flushSync } from "react-dom"
import { Minus, Moon, Plus, Sun } from "lucide-react"
import { ActionMenu, ActionMenuItem } from "@/components/ui/ActionMenu"
import { useEventListener } from "@/hooks/useEventListener"
import { switchColors } from "@/lib/themeTransition"
import { cn } from "@/lib/utils"
import { MIN_ZOOM, type PdfZoom } from "./usePdfZoom"

const CONTROLS_PADDING = 12
const CONTROLS_VICINITY = 80
const ZOOM_PRESETS = [1, 1.25, 1.5, 1.75, 2, 2.5]
const TOUCH_TARGET_CLASS = "pointer-coarse:flex pointer-coarse:min-h-11 pointer-coarse:min-w-11 pointer-coarse:items-center pointer-coarse:justify-center"

/** Controls in the page's top-right corner. With a mouse they show while it is near them over `hostRef`, or while the zoom menu is open. */
export function PdfZoomControls({ hostRef, zoom, topInset, pageRightGap, lightPaper, setLightPaper }: {
  hostRef: RefObject<HTMLElement | null>
  zoom: PdfZoom
  topInset: number
  /** Px between the page's right edge and the viewer's. */
  pageRightGap: number
  lightPaper: boolean
  setLightPaper: Dispatch<SetStateAction<boolean>>
}) {
  const controlsRef = useRef<HTMLDivElement>(null)
  const [nearControls, setNearControls] = useState(false)
  useEventListener(hostRef, "mousemove", (event) => {
    const rect = controlsRef.current?.getBoundingClientRect()
    if (!rect) return
    const dx = Math.max(rect.left - event.clientX, 0, event.clientX - rect.right)
    const dy = Math.max(rect.top - event.clientY, 0, event.clientY - rect.bottom)
    setNearControls(Math.hypot(dx, dy) <= CONTROLS_VICINITY)
  })
  useEventListener(hostRef, "mouseleave", () => setNearControls(false))
  return (
    <div
      ref={controlsRef}
      style={{ top: topInset + CONTROLS_PADDING, right: Math.max(0, pageRightGap) + CONTROLS_PADDING }}
      className={`absolute z-10 flex items-center gap-1 rounded-lg bg-surface-elevated/90 backdrop-blur-sm border border-divider/60 shadow-[var(--shadow-md)] transition-opacity pointer-events-auto has-aria-expanded:opacity-100 has-aria-expanded:pointer-events-auto ${nearControls ? "opacity-100" : "hidden-until-hover pointer-events-none [@media(hover:none)]:pointer-events-auto"}`}
    >
      <button aria-label="Zoom out"
        onClick={() => zoom.step(-1)}
        disabled={zoom.zoom <= MIN_ZOOM}
        className={`rounded-l-lg p-1.5 text-ink-subtle hover:text-ink hover:bg-hover disabled:text-ink-faint disabled:pointer-events-none transition-colors ${TOUCH_TARGET_CLASS}`}
      >
        <Minus className="h-3.5 w-3.5" strokeWidth={2} />
      </button>
      <ActionMenu
        label="Zoom" align="center" className="min-w-0 border border-divider px-0 py-1 shadow-[var(--shadow-lg)]"
        trigger={(open, toggle) => (
          <button
            aria-haspopup="menu" aria-expanded={open} onClick={toggle}
            className={`px-1.5 py-1.5 text-[10px] font-medium tabular-nums text-ink-muted hover:text-ink hover:bg-hover transition-colors select-none ${TOUCH_TARGET_CLASS}`}
          >
            {`${Math.round(zoom.zoom * 100)}%`}
          </button>
        )}
      >
        {(close) => ZOOM_PRESETS.map((preset) => {
          const isCurrent = Math.abs(zoom.zoom - preset) < 0.01
          // Marked by its colour alone, without the check of a `checked` row
          return (
            <ActionMenuItem key={preset} role="menuitemradio" aria-checked={isCurrent}
              onClick={() => { zoom.zoomAt(preset); close() }}
              className={cn("min-h-0 rounded-none px-4 text-[10px] font-medium tabular-nums", isCurrent && "text-ink")}>
              {Math.round(preset * 100)}%
            </ActionMenuItem>
          )
        })}
      </ActionMenu>
      <button aria-label="Zoom in"
        onClick={() => zoom.step(1)}
        disabled={zoom.zoom >= zoom.maxZoom}
        className={`p-1.5 text-ink-subtle hover:text-ink hover:bg-hover disabled:text-ink-faint disabled:pointer-events-none transition-colors in-[.light]:rounded-r-lg ${TOUCH_TARGET_CLASS}`}
      >
        <Plus className="h-3.5 w-3.5" strokeWidth={2} />
      </button>
      <div className="pdf-paper-toggle flex items-center">
        <div className="w-px h-4 bg-divider" />
        <button
          aria-label={lightPaper ? "Dark PDF pages" : "Light PDF pages"}
          onClick={() => switchColors(() => flushSync(() => setLightPaper((light) => !light)))}
          className={`rounded-r-lg p-1.5 text-ink-subtle hover:text-ink hover:bg-hover transition-colors ${TOUCH_TARGET_CLASS}`}
        >
          {lightPaper ? <Moon className="h-3.5 w-3.5" /> : <Sun className="h-3.5 w-3.5" />}
        </button>
      </div>
    </div>
  )
}
