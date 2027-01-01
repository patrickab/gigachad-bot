// The left sidebar's head with the buttons of the app's tools and of the mode that is open, and the view docked in the sidebar.
"use client"

import { PanelLeft, PictureInPicture2 } from "lucide-react"
import { IconButton } from "@/components/ui/IconButton"
import { PanelToggleButton } from "@/components/ui/PanelToggleButton"
import { KeyScopeHandle } from "@/contexts/KeyScope"
import { useStore } from "@/hooks/useStore"
import { CoverCenterButton } from "../CoverCenterButton"
import { sidebarToolKinds, snapViewKind, viewTabItem } from "./defineSnapView"
import { useDetachDrag } from "./detachDrag"
import { Ledge } from "./Ledge"
import { closeView, floatView, openViews, SIDEBAR_DOCK, type OpenView } from "./openViews"
import { isSidebarTool, leaveMode, returnToDefaultView, toggleMode } from "./sidebarTools"
import { BarButton, SnapBar } from "./SnapBar"
import { SnapSlot, useOpenItem } from "./SnapContent"

/** Marks the list of the open mode, which the arrow keys walk. */
export const NAVIGATOR_ATTRIBUTE = "data-mode-navigator"

/** The view docked in the left sidebar, null without one. */
export function useSidebarView(): OpenView | null {
  return useStore(openViews, (views) => views.find((view) => view.dockedIn === SIDEBAR_DOCK && snapViewKind(view.kind)) ?? null)
}

/** The sidebar's top row. Dragging it takes a docked tool out. */
export function SidebarHead({ hasTools, onCollapse }: { hasTools: boolean; onCollapse: () => void }) {
  // Joined, since a selector must return no new object
  const openKinds = useStore(openViews, (views) => views.map(({ kind }) => kind).join(" ")).split(" ")
  const docked = useSidebarView()
  const tool = docked && isSidebarTool(docked) ? docked : null
  const buttons = sidebarToolKinds().filter((kind) => kind.sidebarTool?.scope === "app" || kind.kind === tool?.kind)
  const drag = useDetachDrag({ subject: tool?.id ?? "", id: tool?.id }, (rect) => tool && floatView(tool.id, rect))
  return (
    <div className="flex h-10 shrink-0 items-center gap-1 pl-4 pr-2"
      onPointerDown={(event) => { if (tool && !(event.target as Element).closest("button")) drag(event) }}>
      {hasTools && buttons.map((kind) => (
        <button key={kind.kind} type="button" aria-label={kind.noun} aria-pressed={openKinds.includes(kind.kind)} onClick={() => { if (kind.kind !== tool?.kind || !leaveMode()) toggleMode(kind) }}
          className="rounded-md p-1 text-ink-subtle transition-colors hover:bg-surface-elevated hover:text-ink aria-pressed:text-ink">
          <kind.icon aria-hidden className="h-4 w-4" />
        </button>
      ))}
      <div className="ml-auto flex items-center">
        {tool && <IconButton icon={PictureInPicture2} label={`Float ${snapViewKind(tool.kind)?.noun}`} onClick={() => floatView(tool.id)} />}
        <PanelToggleButton side="left" open onClick={onCollapse} openLabel="Open sidebar" closeLabel="Close sidebar" />
      </div>
    </div>
  )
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
    closeView(view.id)
    openItem(item)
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
