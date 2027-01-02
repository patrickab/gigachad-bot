// The buttons that take what a tab shows out into a floating window.
"use client"

import { useContext, useRef } from "react"
import { PictureInPicture2 } from "lucide-react"
import { IconButton } from "@/components/ui/IconButton"
import { useTab } from "@/contexts/TabContext"
import { openSnapView, type SnapViewKind } from "@/components/ui/snap-view/defineSnapView"
import { useDetachDrag } from "@/components/ui/snap-view/detachDrag"
import { floatViewsOfTab, type SnapRect } from "@/components/ui/snap-view/openViews"
import { cn } from "@/lib/utils"
import { useLeaveOnceSaved } from "@/features/editor/openDocuments"
import { TabStripContext } from "@/features/navigation/tabs"

/**
 * Move what the tab shows into a floating window, by a click or by dragging the button out.
 * - A tab opened for it closes and its docked views float too, any other tab shows its chat again
 * - Unsaved text is stored first: nothing moves when that fails, or the tab shows something else by then
 */
export function FloatViewButton({ kind, path, title, repo, className }: { kind: SnapViewKind; path: string; title?: string; repo?: string | null; className?: string }) {
  const { tab, dropItem } = useTab()
  const strip = useContext(TabStripContext)
  const leaveOnceSaved = useLeaveOnceSaved(path)
  const isSaving = useRef(false)
  const detach = async (rect?: SnapRect) => {
    if (isSaving.current) return null
    isSaving.current = true
    return leaveOnceSaved(() => {
      const closesTab = Boolean(tab.openedFrom && strip)
      if (closesTab) floatViewsOfTab(tab.id)
      // Last, so it lies on top of them
      const id = openSnapView(kind, { path, projectSlug: tab.projectSlug, title, repo }, rect)
      if (closesTab) strip?.close(tab.id)
      else dropItem()
      return id
    }).finally(() => { isSaving.current = false })
  }
  const startDrag = useDetachDrag({ subject: path }, detach)
  return (
    <IconButton
      icon={PictureInPicture2}
      label={`Float ${kind.noun}`}
      onClick={() => void detach()}
      onPointerDown={startDrag}
      className={cn("size-8.5 touch-none rounded-full text-ink-muted [&>svg]:size-4", className)}
    />
  )
}
