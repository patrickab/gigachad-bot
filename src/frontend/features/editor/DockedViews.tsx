// The snap views docked in the enclosing tab, each a tab of its side panel.
"use client"

import { useReportCovered } from "@/components/ui/snap-view/content"
import { snapViewKind, type SnapViewKind } from "@/components/ui/snap-view/defineSnapView"
import { useDetachDrag } from "@/components/ui/snap-view/detachDrag"
import { closeView, floatView, openViews, type OpenView } from "@/components/ui/snap-view/openViews"
import { SnapControls, SnapSlot } from "@/components/ui/snap-view/SnapContent"
import { useTabId } from "@/contexts/TabContext"
import { useStore } from "@/hooks/useStore"
import { PinnedPanel, usePanelTabShown } from "./FilePanel"

/** After the pinned tabs of a thread. */
const VIEW_TAB_ORDER = 6

function ViewTab({ view, kind }: { view: OpenView; kind: SnapViewKind }) {
  const title = kind.useTitle(view)
  const drag = useDetachDrag({ subject: view.id, id: view.id }, (rect) => floatView(view.id, rect))
  const panelTab = `view:${view.id}`
  useReportCovered(view.id, !usePanelTabShown(panelTab))
  return (
    <PinnedPanel
      id={panelTab} label={title} icon={kind.icon} order={VIEW_TAB_ORDER} isHeld revealKey={String(view.shown)}
      onClose={() => closeView(view.id)} detach={{ label: `Float ${kind.noun}`, onClick: () => floatView(view.id), onPress: drag }}
    >
      {kind.hasControls && <div className="flex h-6 shrink-0 items-center border-b border-divider px-2"><SnapControls id={view.id} /></div>}
      <SnapSlot id={view.id} />
    </PinnedPanel>
  )
}

export function DockedViews() {
  const tabId = useTabId()
  const views = useStore(openViews)
  if (tabId === null) return null
  return views.filter((view) => view.dockedIn === tabId).map((view) => {
    const kind = snapViewKind(view.kind)
    return kind && <ViewTab key={view.id} view={view} kind={kind} />
  })
}
