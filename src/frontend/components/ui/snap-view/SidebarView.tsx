// The view docked in the left sidebar.
"use client"

import { PanelLeft, PictureInPicture2 } from "lucide-react"
import { KeyScopeHandle } from "@/contexts/KeyScope"
import { useStore } from "@/hooks/useStore"
import { CoverCenterButton } from "../CoverCenterButton"
import { closeSavedView, snapViewKind, viewTabItem } from "./defineSnapView"
import { useDetachDrag } from "./detachDrag"
import { Ledge } from "./Ledge"
import { floatView, openViews, SIDEBAR_DOCK, type OpenView } from "./openViews"
import { returnToDefaultView } from "./sidebarTools"
import { BarButton, SnapBar } from "./SnapBar"
import { SnapSlot, useOpenItem } from "./SnapContent"

/** Marks the list of the open mode, which the arrow keys walk. */
export const NAVIGATOR_ATTRIBUTE = "data-mode-navigator"

/** The view docked in the left sidebar, null without one. */
export function useSidebarView(): OpenView | null {
  return useStore(openViews, (views) => views.find((view) => view.dockedIn === SIDEBAR_DOCK && snapViewKind(view.kind)) ?? null)
}

/** `view` filling the left sidebar: one with a ledge has just that, any other that is no tool a bar with a button for `onCollapse`. */
export function SidebarView({ view, onCollapse }: { view: OpenView; onCollapse: () => void }) {
  const drag = useDetachDrag({ subject: view.id, id: view.id }, (rect) => floatView(view.id, rect))
  const openItem = useOpenItem()
  const kind = snapViewKind(view.kind)
  if (!kind) return null
  const showLarge = () => {
    const item = viewTabItem(kind, view)
    if (!item) return
    void closeSavedView(view, kind, () => openItem(item))
  }
  if (kind.hasLedge) return (
    <div className="relative flex min-h-0 flex-1 flex-col">
      <KeyScopeHandle name={view.id} className="pointer-events-none absolute inset-x-0 top-0 z-50">
        <Ledge place="sidebar" noun={kind.noun} onMove={showLarge} />
      </KeyScopeHandle>
      <SnapSlot id={view.id} />
    </div>
  )
  return (
    <div className="flex min-h-0 flex-1 flex-col outline-none" tabIndex={-1} {...(kind.sidebarTool && { [NAVIGATOR_ATTRIBUTE]: "" })}>
      {!kind.sidebarTool && (
        <SnapBar view={view} kind={kind} onPress={drag} onClosed={returnToDefaultView} leading={<BarButton icon={PanelLeft} label="Close sidebar" onClick={onCollapse} />}>
          <CoverCenterButton button={BarButton} />
          <BarButton icon={PictureInPicture2} label={`Float ${kind.noun}`} onClick={() => floatView(view.id)} />
        </SnapBar>
      )}
      <SnapSlot id={view.id} />
    </div>
  )
}
