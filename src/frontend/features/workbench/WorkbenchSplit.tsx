// The workbench's editor and rendered-file split: the view switch, the panes' shared layout and the page resize handles.
"use client"

import { useCallback, type PointerEvent, type RefObject } from "react"
import type { PdfPageBox } from "@/components/content/PdfViewer"
import { RENDER_WIDTH } from "@/components/content/pdf/pdfLayout"
import { useElementSize } from "@/hooks/useElementSize"
import { Columns2, FileText, Terminal } from "lucide-react"
import { PillTabs } from "@/components/ui/PillTabs"
import { BarButton } from "@/components/ui/snap-view/SnapBar"
import { BARRIER_TOP_PX } from "@/components/ui/top-bar/TopBarFit"
import { capturePointerDrag } from "@/lib/pointer"
import { DEVICE_SETTINGS, readDeviceSetting, useDeviceSetting } from "@/lib/settings/deviceSettings"

export type WorkbenchView = "editor" | "split" | "render"

/** Shared by the editor's and the rendered page: same width and top edge, `height` is the editor's. */
export type PaneLayout = PdfPageBox & {
  height: number
  /** The pane fills a window's or panel's frame, its page has no card of its own. */
  isFramed?: boolean
}

export type WorkbenchSide = "editor" | "render"

/** The view, remembered on this device, and `show(side)` to bring a hidden side back. A framed document has its own view, without split. */
export function useWorkbenchView(isFramed = false): [WorkbenchView, (view: WorkbenchView) => void, (side: WorkbenchSide) => void] {
  const [view, setView] = useDeviceSetting(DEVICE_SETTINGS.workbenchView)
  const [framedView, setFramedView] = useDeviceSetting(DEVICE_SETTINGS.workbenchFramedView)
  const setPane = useCallback((next: WorkbenchView) => { if (next !== "split") setFramedView(next) }, [setFramedView])
  // Reads the view it changes, so a call from an answer that arrived later sees the view of that moment
  const show = useCallback((side: WorkbenchSide) => {
    const current = readDeviceSetting(DEVICE_SETTINGS.workbenchView)
    if (current !== "split" && current !== side) setView("split")
  }, [setView])
  return isFramed ? [framedView, setPane, setFramedView] : [view, setView, show]
}

// The sidebar's 20 px spacing, of which the split's own padding adds 10 to the sides
const MARGIN_X = 10
const PANE_BOTTOM_PX = 20

const MIN_PAGE_WIDTH = 320

export interface PageResize {
  max: number
  setWidth: (width: number) => void
  reset: () => void
}

/** The page layout in the split area of `areaRef`. `resize` sets a single view's page width, null in split view or a frame. */
export function usePaneLayout(areaRef: RefObject<HTMLElement | null>, view: WorkbenchView, isFramed = false): { layout: PaneLayout; resize: PageResize | null } {
  const area = useElementSize(areaRef)
  const [stored, setWidth] = useDeviceSetting(DEVICE_SETTINGS.workbenchPageWidth)
  if (isFramed) return { layout: { width: Math.floor(area.width), top: 0, bottom: 0, height: area.height, isFramed }, resize: null }
  const chosen = stored !== null && stored >= MIN_PAGE_WIDTH ? stored : null
  const paneWidth = view === "split" ? area.width / 2 : area.width
  const max = Math.max(0, Math.floor(paneWidth - 2 * MARGIN_X))
  const fallback = Math.min(RENDER_WIDTH, max)
  const single = view !== "split"
  const width = Math.max(0, Math.floor(single && chosen !== null ? Math.min(max, Math.max(MIN_PAGE_WIDTH, chosen)) : fallback))
  const layout = { width, top: BARRIER_TOP_PX, bottom: PANE_BOTTOM_PX, height: Math.max(0, area.height - BARRIER_TOP_PX - PANE_BOTTOM_PX) }
  const resize = single ? { max, setWidth: (next: number) => setWidth(Math.round(next)), reset: () => setWidth(null) } : null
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

const VIEW_OPTIONS = [
  { value: "editor", icon: Terminal, ariaLabel: "Editor only" },
  { value: "split", icon: Columns2, ariaLabel: "Split view" },
  { value: "render", icon: FileText, ariaLabel: "Preview only" },
] as const

export function WorkbenchViewSwitch({ view, onChange }: { view: WorkbenchView; onChange: (view: WorkbenchView) => void }) {
  return <PillTabs options={VIEW_OPTIONS.map(({ icon: Icon, ...option }) => ({ ...option, label: <Icon className="h-3.5 w-3.5" /> }))} value={view} onChange={onChange} pillClassName="px-2" />
}

/** The view switch in a framed document's bar, without split. */
export function FramedViewSwitch({ view, onChange }: { view: WorkbenchView; onChange: (view: WorkbenchView) => void }) {
  return VIEW_OPTIONS.filter(({ value }) => value !== "split").map(({ value, icon, ariaLabel }) => (
    <BarButton key={value} icon={icon} label={ariaLabel} isPressed={view === value} onClick={() => onChange(value)} />
  ))
}
