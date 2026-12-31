// The buttons that take what a tab shows out into a floating window.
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
 * Move what the tab shows into a floating window, by a click or by dragging the button out.
 * - A tab opened for it closes and its docked views float too, any other tab shows its chat again
 * - Unsaved text is stored first: nothing moves when that fails, or the tab shows something else by then
 */
export function FloatViewButton({ kind, path, title, repo, className }: { kind: SnapViewKind; path: string; title?: string; repo?: string | null; className?: string }) {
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
    if (isSaving.current) return null
    isSaving.current = true
    const isSaved = await saveOpenDocument(path).finally(() => { isSaving.current = false })
    const now = shown.current
    if (!isSaved || now?.path !== path || now.tab.id !== tab.id) return null
    const closesTab = Boolean(now.tab.openedFrom && now.strip)
    if (closesTab) floatViewsOfTab(tab.id)
    // Last, so it lies on top of them
    const id = openSnapView(kind, { path, projectSlug: now.tab.projectSlug, title, repo }, rect)
    if (closesTab) now.strip?.close(tab.id)
    else now.dropItem()
    return id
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

/** Move the workbench's document into a floating window, by a click or by dragging the button out; the chat then fills the tab. */
export function FloatWorkbenchButton({ path, projectSlug }: { path: string; projectSlug: string | null }) {
  const { tab } = useTab()
  const float = (rect?: SnapRect) => floatOwnView(workbenchView.kind, tab.id, { path, projectSlug }, rect)
  const startDrag = useDetachDrag({ subject: path }, float)
  return <IconButton icon={PictureInPicture2} label="Float document" onClick={() => float()} onPointerDown={startDrag} className="size-8.5 touch-none rounded-full text-ink-muted [&>svg]:size-4" />
}
