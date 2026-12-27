// The left sidebar's head with the buttons of its tools (`sidebarTools.ts`), and the view docked below it.
// - The head stays the same whether the sidebar shows the navigation or a tool, only the tool's button lights up
// - A docked view that is no tool, e.g. a canvas, brings the bar with its name instead
"use client"

import { PanelLeft, PictureInPicture2 } from "lucide-react"
import { IconButton } from "@/components/ui/IconButton"
import { PanelToggleButton } from "@/components/ui/PanelToggleButton"
import { useStore } from "@/hooks/useStore"
import { sidebarToolKinds, snapViewKind } from "./defineSnapView"
import { useDetachDrag } from "./detachDrag"
import { floatView, openViews, SIDEBAR_DOCK, type OpenView } from "./openViews"
import { isSidebarTool, toggleSidebarTool } from "./sidebarTools"
import { BarButton, SnapBar } from "./SnapBar"
import { SnapSlot } from "./SnapContent"

/** The view docked in the left sidebar, null without one. */
export function useSidebarView(): OpenView | null {
  return useStore(openViews, (views) => views.find((view) => view.dockedIn === SIDEBAR_DOCK && snapViewKind(view.kind)) ?? null)
}

/** The sidebar's top row. A docked tool is taken out by its button or by dragging the row. */
export function SidebarHead({ hasTools, onCollapse }: { hasTools: boolean; onCollapse: () => void }) {
  // Joined: a selector returns no new object
  const openKinds = useStore(openViews, (views) => views.map(({ kind }) => kind).join(" ")).split(" ")
  const docked = useSidebarView()
  const tool = docked && isSidebarTool(docked) ? docked : null
  const drag = useDetachDrag({ subject: tool?.id ?? "", id: tool?.id }, (rect) => tool && floatView(tool.id, rect))
  return (
    <div className="flex h-10 shrink-0 items-center gap-1 pl-4 pr-2"
      onPointerDown={(event) => { if (tool && !(event.target as Element).closest("button")) drag(event) }}>
      {hasTools && sidebarToolKinds().map((kind) => (
        <button key={kind.kind} type="button" aria-label={kind.noun} aria-pressed={openKinds.includes(kind.kind)} onClick={() => toggleSidebarTool(kind)}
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

/** `view` filling the left sidebar: a tool under the sidebar's own head, any other under its bar, where `onCollapse` shuts the sidebar. */
export function SidebarView({ view, onCollapse }: { view: OpenView; onCollapse: () => void }) {
  const drag = useDetachDrag({ subject: view.id, id: view.id }, (rect) => floatView(view.id, rect))
  const kind = snapViewKind(view.kind)
  if (!kind) return null
  return (
    <div className="flex min-h-0 flex-1 flex-col">
      {!kind.sidebarTool && (
        <SnapBar view={view} kind={kind} onPress={drag} leading={<BarButton icon={PanelLeft} label="Close sidebar" onClick={onCollapse} />}>
          <BarButton icon={PictureInPicture2} label={`Float ${kind.noun}`} onClick={() => floatView(view.id)} />
        </SnapBar>
      )}
      <SnapSlot id={view.id} />
    </div>
  )
}
