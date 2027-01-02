// The snap views docked in the enclosing tab, each a tab of its side panel.
"use client"

import { useReportCovered } from "@/components/ui/snap-view/content"
import { closeSavedView, snapViewKind, type SnapViewKind } from "@/components/ui/snap-view/defineSnapView"
import { useDetachDrag } from "@/components/ui/snap-view/detachDrag"
import { floatView, openViews, type OpenView } from "@/components/ui/snap-view/openViews"
import { SnapSlot } from "@/components/ui/snap-view/SnapContent"
import { useTabId } from "@/contexts/TabContext"
import { useStore } from "@/hooks/useStore"
import { PinnedPanel, usePanelTabShown } from "./FilePanel"

function ViewTab({ view, kind }: { view: OpenView; kind: SnapViewKind }) {
  const title = kind.useTitle(view)
  const drag = useDetachDrag({ subject: view.id, id: view.id }, (rect) => floatView(view.id, rect))
  const panelTab = `view:${view.id}`
  useReportCovered(view.id, !usePanelTabShown(panelTab))
  return (
    <PinnedPanel
      id={panelTab} label={title} icon={kind.icon} place="view" isHeld revealKey={String(view.shown)}
      onClose={() => void closeSavedView(view, kind)} detach={{ label: `Float ${kind.noun}`, onClick: () => floatView(view.id), onPress: drag }}
    >
      <SnapSlot id={view.id} />
    </PinnedPanel>
  )
}

export function DockedViews() {
  const tabId = useTabId()
  const views = useStore(openViews)
  if (tabId === null) return null
  return views.filter((view) => view.dockedIn === tabId && !view.isStage).map((view) => {
    const kind = snapViewKind(view.kind)
    return kind && <ViewTab key={view.id} view={view} kind={kind} />
  })
}
