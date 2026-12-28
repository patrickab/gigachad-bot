// The workbench's document as a view that floats and snaps, while its chat fills the tab.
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

export interface WorkbenchSnap {
  id: string
  /** True once the document left the tab, also while it is put away. */
  isFramed: boolean
}

export function useWorkbenchSnap(): WorkbenchSnap {
  const loose = useId()
  const id = ownedViewId(workbenchView.kind, useTabId() ?? loose)
  return { id, isFramed: useStore(openViews, (views) => views.some((view) => view.id === id)) }
}
