"use client"

import { useContext, useLayoutEffect, useRef } from "react"
import { PictureInPicture2 } from "lucide-react"
import { IconButton } from "@/components/ui/IconButton"
import { useTab } from "@/contexts/TabContext"
import { openSnapView, type SnapViewKind } from "@/components/ui/snap-view/defineSnapView"
import { useDetachDrag } from "@/components/ui/snap-view/detachDrag"
import { floatOwnView, floatViewsOfTab, type SnapRect } from "@/components/ui/snap-view/openViews"
import { cn } from "@/lib/utils"
import { saveOpenDocument } from "@/features/editor/openDocuments"
import { workbenchView } from "@/features/workbench/snapWorkbenchView"
import { TabStripContext } from "@/features/navigation/tabs"

/**
 * Take what the tab shows, as the view `kind`, out of it into a floating window, by a click or by dragging the button out.
 *
 * - A tab opened for it closes, which shows the tab it was opened over again; views docked in it float too
 * - Any other tab shows its chat again
 * - Unsaved text is stored first, as the window reads the stored one; when that fails, or the tab shows something else by then, nothing moves
 */
export function FloatViewButton({ kind, path, title, className }: { kind: SnapViewKind; path: string; title?: string; className?: string }) {
  const { tab, dropItem } = useTab()
  const strip = useContext(TabStripContext)
  // Saving takes a moment, in which tabs can change: the move acts on what is shown after it
  const shown = useRef<{ tab: typeof tab; dropItem: typeof dropItem; strip: typeof strip; path: string } | null>(null)
  useLayoutEffect(() => {
    shown.current = { tab, dropItem, strip, path }
    return () => { shown.current = null }
  }, [tab, dropItem, strip, path])
  const isSaving = useRef(false)
  const detach = async (rect?: SnapRect) => {
    if (isSaving.current) return
    isSaving.current = true
    const isSaved = await saveOpenDocument(path).finally(() => { isSaving.current = false })
    const now = shown.current
    if (!isSaved || now?.path !== path || now.tab.id !== tab.id) return
    const closesTab = Boolean(now.tab.openedFrom && now.strip)
    if (closesTab) floatViewsOfTab(tab.id)
    // Last, so it lies on top of them
    openSnapView(kind, { path, projectSlug: now.tab.projectSlug, title }, rect)
    if (closesTab) now.strip?.close(tab.id)
    else now.dropItem()
  }
  const startDrag = useDetachDrag({ subject: path, from: "tab" }, (rect) => void detach(rect))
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

/** Take the document of the tab's workbench out into a window, by a click or by dragging the button out; its chat then fills the tab. */
export function FloatWorkbenchButton({ path, projectSlug }: { path: string; projectSlug: string | null }) {
  const { tab } = useTab()
  const float = (rect?: SnapRect) => floatOwnView(workbenchView.kind, tab.id, { path, projectSlug }, rect)
  const startDrag = useDetachDrag({ subject: path, from: "tab" }, float)
  return <IconButton icon={PictureInPicture2} label="Float document" onClick={() => float()} onPointerDown={startDrag} className="size-8.5 touch-none rounded-full text-ink-muted [&>svg]:size-4" />
}
