"use client"

import { useCallback, useEffect, useState, type PointerEvent, type RefObject } from "react"
import type { PdfPageBox } from "@/components/content/PdfViewer"
import { RENDER_WIDTH } from "@/components/content/pdf/pdfLayout"
import { useElementSize } from "@/hooks/useElementSize"
import { Columns2, FileText, Terminal } from "lucide-react"
import { PillTabs } from "@/components/ui/PillTabs"
import { readStorage, removeStorage, writeStorage } from "@/lib/storage"

/** What the editor and rendered file split shows: one pane or both side by side. */
export type WorkbenchView = "editor" | "split" | "render"

/** Where the editor and the rendered file sit in their panes: same width, same top edge, `height` is the editor's. */
export type PaneLayout = PdfPageBox & { height: number }

const STORAGE_KEY = "workbench_view"

/** One of the split's two panes: Neovim's page or the rendered file. */
export type WorkbenchSide = "editor" | "render"

/** The view, remembered on this device for every workbench tab, and `show(side)`, which brings `side` back when the view hides it. */
export function useWorkbenchView(): [WorkbenchView, (view: WorkbenchView) => void, (side: WorkbenchSide) => void] {
  const [view, setView] = useState<WorkbenchView>(() => {
    const stored = readStorage(STORAGE_KEY)
    return stored === "editor" || stored === "render" ? stored : "split"
  })
  useEffect(() => { writeStorage(STORAGE_KEY, view) }, [view])
  // Reads the view it changes, so a call from an answer that arrived later sees the view of that moment
  const show = useCallback((side: WorkbenchSide) => setView((current) => current === "split" || current === side ? current : "split"), [])
  return [view, setView, show]
}

/** Space around each pane's content, the sidebar's: 20 px to the sides (10 here, the split's own padding adds 10) and the bottom, below the top bar the same 14 px the bar keeps above itself (`BARRIER_TOP` is 68 px). */
const MARGIN_X = 10
const PANE_TOP_PX = 68
const PANE_BOTTOM_PX = 20

const WIDTH_KEY = "workbench_page_width"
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
 */
export function usePaneLayout(areaRef: RefObject<HTMLElement | null>, view: WorkbenchView): { layout: PaneLayout; resize: PageResize | null } {
  const area = useElementSize(areaRef)
  const [chosen, setChosen] = useState<number | null>(() => {
    const stored = Number(readStorage(WIDTH_KEY))
    return Number.isFinite(stored) && stored >= MIN_PAGE_WIDTH ? stored : null
  })
  const paneWidth = view === "split" ? area.width / 2 : area.width
  const max = Math.max(0, Math.floor(paneWidth - 2 * MARGIN_X))
  const fallback = Math.min(RENDER_WIDTH, max)
  const single = view !== "split"
  const width = Math.max(0, Math.floor(single && chosen !== null ? Math.min(max, Math.max(MIN_PAGE_WIDTH, chosen)) : fallback))
  const layout = { width, top: PANE_TOP_PX, bottom: PANE_BOTTOM_PX, height: Math.max(0, area.height - PANE_TOP_PX - PANE_BOTTOM_PX) }
  const setWidth = useCallback((next: number | null) => {
    setChosen(next)
    if (next === null) removeStorage(WIDTH_KEY)
    else writeStorage(WIDTH_KEY, String(next))
  }, [])
  const resize = single ? { max, setWidth: (next: number) => setWidth(Math.round(next)), reset: () => setWidth(null) } : null
  return { layout, resize }
}

/** Strips on both edges of a single-pane page, styled like the sidebars' resize edge,: dragging either resizes the centered page symmetrically, a double click restores the default. Fills its positioned parent. */
export function PageResizeHandles({ layout, resize }: { layout: PaneLayout; resize: PageResize }) {
  const drag = (side: 1 | -1) => (event: PointerEvent<HTMLDivElement>) => {
    event.preventDefault()
    const target = event.currentTarget
    target.setPointerCapture(event.pointerId)
    const startX = event.clientX
    const startWidth = layout.width
    const move = (e: globalThis.PointerEvent) => resize.setWidth(Math.min(resize.max, Math.max(MIN_PAGE_WIDTH, startWidth + 2 * side * (e.clientX - startX))))
    const end = () => {
      target.removeEventListener("pointermove", move)
      target.removeEventListener("pointerup", end)
      target.removeEventListener("pointercancel", end)
    }
    target.addEventListener("pointermove", move)
    target.addEventListener("pointerup", end)
    target.addEventListener("pointercancel", end)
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
  { value: "editor", label: <Terminal className="h-3.5 w-3.5" />, ariaLabel: "Editor only" },
  { value: "split", label: <Columns2 className="h-3.5 w-3.5" />, ariaLabel: "Split view" },
  { value: "render", label: <FileText className="h-3.5 w-3.5" />, ariaLabel: "Preview only" },
] as const

/** Top-bar switch between editor only, both side by side, and the rendered file only. */
export function WorkbenchViewSwitch({ view, onChange }: { view: WorkbenchView; onChange: (view: WorkbenchView) => void }) {
  return <PillTabs options={VIEW_OPTIONS} value={view} onChange={onChange} pillClassName="px-2" />
}
