// The workbench's editor and rendered-file split: the view switch, the panes' shared layout and the page-edge resize handles.
// - The view and a single view's page width are device settings, shared by every workbench tab
// - The resize handles capture the pointer (lib/pointer.ts) and leave the page's cursor and selection alone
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

/** What the editor and rendered file split shows: one pane or both side by side. */
export type WorkbenchView = "editor" | "split" | "render"

/** Where the editor and the rendered file sit in their panes: same width, same top edge, `height` is the editor's. */
export type PaneLayout = PdfPageBox & {
  height: number
  /** The pane fills a window's or panel's frame, its page has no card of its own. */
  isFramed?: boolean
}

/** One of the split's two panes: Neovim's page or the rendered file. */
export type WorkbenchSide = "editor" | "render"

/** The view, remembered on this device for every workbench tab, and `show(side)`, which brings `side` back when the view hides it. A framed document has a view of its own, without the split. */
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

/** Space around each pane's content, the sidebar's: 20 px to the sides (10 here, the split's own padding adds 10) and the bottom, below the top bar the same 14 px the bar keeps above itself (`BARRIER_TOP_PX`). */
const MARGIN_X = 10
const PANE_BOTTOM_PX = 20

/** Narrowest page a drag can make. */
const MIN_PAGE_WIDTH = 320

/** What the page-edge handles of a single-pane view do. */
export interface PageResize {
  /** Widest page that fits the pane. */
  max: number
  setWidth: (width: number) => void
  /** Back to the default width. */
  reset: () => void
}

/**
 * Where Neovim and the rendered file sit in a pane of the split in `areaRef`: same width, same top edge.
 *
 * - Split view: each page fills its half up to the PDF viewer's `RENDER_WIDTH` cap, centered, so opening a side panel only changes the width
 * - Single view: the page may be dragged wider or narrower (`resize`, remembered on this device for both single views); without a chosen width it is the split's default
 * - `height` ends `PANE_BOTTOM_PX` above the bottom, the rendered pane scrolls inside it
 * - `isFramed`: the pane fills its frame without margins
 */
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

/** Strips on both edges of a single-pane page, styled like the sidebars' resize edge,: dragging either resizes the centered page symmetrically, a double click restores the default. Fills its positioned parent. */
export function PageResizeHandles({ layout, resize }: { layout: PaneLayout; resize: PageResize }) {
  const drag = (side: 1 | -1) => (event: PointerEvent<HTMLDivElement>) => {
    event.preventDefault()
    const startX = event.clientX
    const startWidth = layout.width
    capturePointerDrag(event.currentTarget, event.pointerId, {
      onMove: (moved) => resize.setWidth(Math.min(resize.max, Math.max(MIN_PAGE_WIDTH, startWidth + 2 * side * (moved.clientX - startX)))),
    })
  }
  // The sidebars' strip (`SidePanel`), inside the page's edge and clipped by its corners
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

/** Top-bar switch between editor only, both side by side, and the rendered file only. */
export function WorkbenchViewSwitch({ view, onChange }: { view: WorkbenchView; onChange: (view: WorkbenchView) => void }) {
  return <PillTabs options={VIEW_OPTIONS.map(({ icon: Icon, ...option }) => ({ ...option, label: <Icon className="h-3.5 w-3.5" /> }))} value={view} onChange={onChange} pillClassName="px-2" />
}

/** The switch of a framed document's bar: Neovim or the rendered file. */
export function FramedViewSwitch({ view, onChange }: { view: WorkbenchView; onChange: (view: WorkbenchView) => void }) {
  return VIEW_OPTIONS.filter(({ value }) => value !== "split").map(({ value, icon, ariaLabel }) => (
    <BarButton key={value} icon={icon} label={ariaLabel} isPressed={view === value} onClick={() => onChange(value)} />
  ))
}
