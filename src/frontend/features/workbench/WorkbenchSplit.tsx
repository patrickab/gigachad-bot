"use client"

import { useCallback, useEffect, useState, type RefObject } from "react"
import type { PdfPageBox } from "@/components/content/PdfViewer"
import { RENDER_WIDTH } from "@/components/content/pdf/pdfLayout"
import { useElementSize } from "@/hooks/useElementSize"
import { Columns2, FileText, Terminal } from "lucide-react"
import { PillTabs } from "@/components/ui/PillTabs"
import { readStorage, writeStorage } from "@/lib/storage"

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

/**
 * Where Neovim and the rendered file sit in a pane of the split in `areaRef`: same width, same top edge.
 *
 * - Width fills the pane up to the PDF viewer's `RENDER_WIDTH` cap, centered, so opening a side panel only changes the width
 * - `height` ends `PANE_BOTTOM_PX` above the bottom, the rendered pane scrolls inside it
 */
export function usePaneLayout(areaRef: RefObject<HTMLElement | null>, view: WorkbenchView): PaneLayout {
  const area = useElementSize(areaRef)
  const paneWidth = view === "split" ? area.width / 2 : area.width
  const width = Math.max(0, Math.floor(Math.min(RENDER_WIDTH, paneWidth - 2 * MARGIN_X)))
  return { width, top: PANE_TOP_PX, bottom: PANE_BOTTOM_PX, height: Math.max(0, area.height - PANE_TOP_PX - PANE_BOTTOM_PX) }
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
