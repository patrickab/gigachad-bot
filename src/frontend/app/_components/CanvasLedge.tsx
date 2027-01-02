// The ledge of a canvas that fills the center: it takes the canvas into the left sidebar, and what it was opened over shows again beside it.
"use client"

import { useContext } from "react"
import { flushSync } from "react-dom"
import { Ledge } from "@/components/ui/snap-view/Ledge"
import { floatViewsOfTab, openView } from "@/components/ui/snap-view/openViews"
import { showInSidebar } from "@/components/ui/snap-view/sidebarTools"
import { CloseTabContext, useTab } from "@/contexts/TabContext"
import { useLeaveOnceSaved } from "@/features/editor/openDocuments"
import { canvasView } from "@/features/editor/snapViews"

/** Let go of what the tab shows: a tab opened for it closes and its docked views float, any other shows its chat. */
export function useLeaveItem(): () => void {
  const { tab, dropItem } = useTab()
  const closeTab = useContext(CloseTabContext)
  return () => {
    if (!tab.openedFrom || !closeTab) return dropItem()
    floatViewsOfTab(tab.id)
    closeTab(tab.id)
  }
}

export function CanvasLedge({ path, projectSlug }: { path: string; projectSlug: string | null }) {
  const leaveItem = useLeaveItem()
  const leaveOnceSaved = useLeaveOnceSaved(path)
  const moveToSidebar = () => void leaveOnceSaved(() => {
    // The tab that comes to the front may bring a mode of its own into the sidebar, which would cover the canvas
    flushSync(leaveItem)
    showInSidebar(openView(canvasView.kind, { path, projectSlug }))
  })
  return <Ledge place="center" noun={canvasView.noun} onMove={moveToSidebar} />
}
