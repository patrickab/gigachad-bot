"use client"

import { PanelLeft, PictureInPicture2 } from "lucide-react"
import { useStore } from "@/hooks/useStore"
import { snapViewKind } from "./defineSnapView"
import { useDetachDrag } from "./detachDrag"
import { floatView, openViews, SIDEBAR_DOCK, type OpenView } from "./openViews"
import { BarButton, SnapBar } from "./SnapBar"
import { SnapSlot } from "./SnapContent"

/** The view docked in the left sidebar, null without one. */
export function useSidebarView(): OpenView | null {
  return useStore(openViews, (views) => views.find((view) => view.dockedIn === SIDEBAR_DOCK && snapViewKind(view.kind)) ?? null)
}

/** `view` filling the left sidebar under its bar. `onCollapse` shuts the sidebar, whose own button it hides. */
export function SidebarView({ view, onCollapse }: { view: OpenView; onCollapse: () => void }) {
  const drag = useDetachDrag({ subject: view.id, id: view.id, from: "sidebar" }, (rect) => floatView(view.id, rect))
  const kind = snapViewKind(view.kind)
  if (!kind) return null
  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <SnapBar view={view} kind={kind} onPress={drag} leading={<BarButton icon={PanelLeft} label="Close sidebar" onClick={onCollapse} />}>
        <BarButton icon={PictureInPicture2} label={`Float ${kind.noun}`} onClick={() => floatView(view.id)} />
      </SnapBar>
      <SnapSlot id={view.id} />
    </div>
  )
}
