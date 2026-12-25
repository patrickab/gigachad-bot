// The workbench's document as a view that floats and snaps (`components/ui/snap-view`), while its chat fills the tab.
// - The tab renders the document wherever it shows (`OwnSnapContent`), so Neovim, its unsaved text and a running build go on
// - A framed document shows one pane; its bar switches between Neovim and the rendered file. The split is the tab's alone
"use client"

import { useId } from "react"
import { FileText } from "lucide-react"
import { defineSnapView } from "@/components/ui/snap-view/defineSnapView"
import { openViews, ownedViewId } from "@/components/ui/snap-view/openViews"
import { fileItem, useTabId } from "@/contexts/TabContext"
import { useDocumentTitle } from "@/features/editor/snapViews"
import { useStore } from "@/hooks/useStore"

export const workbenchView = defineSnapView({
  kind: "workbench",
  noun: "document",
  icon: FileText,
  useTitle: useDocumentTitle,
  hasControls: true,
  // Its tab keeps the path current
  showsFile: false,
  tabItem: ({ path, projectSlug }) => fileItem(path, projectSlug, true),
})

/** Where a workbench's document shows: `isFramed` once it left the tab, also while it is put away. */
export interface WorkbenchSnap {
  id: string
  isFramed: boolean
}

/** Where the document of the enclosing tab's workbench shows. */
export function useWorkbenchSnap(): WorkbenchSnap {
  const loose = useId()
  const id = ownedViewId(workbenchView.kind, useTabId() ?? loose)
  return { id, isFramed: useStore(openViews, (views) => views.some((view) => view.id === id)) }
}
