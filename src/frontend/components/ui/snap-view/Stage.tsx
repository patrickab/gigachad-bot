// The middle of a tab: a view opened on its stage slides over the chat, which stays mounted beneath and cannot be reached meanwhile.
"use client"

import { useEffect, type ReactNode } from "react"
import { ArrowLeft, PictureInPicture2 } from "lucide-react"
import { BARLESS_CLASS } from "@/components/ui/center"
import { CENTER_SURFACE_CLASS, CenterCanvas, CenterCard } from "@/components/ui/CenterCard"
import { useTabId } from "@/contexts/TabContext"
import { useStore } from "@/hooks/useStore"
import { cn } from "@/lib/utils"
import { snapViewKind } from "./defineSnapView"
import { useDetachDrag } from "./detachDrag"
import { closeView, endLeavingStage, floatView, holdLeavingStages, leavingStages, openViews, type OpenView } from "./openViews"
import { BarButton, SnapBar } from "./SnapBar"
import { SnapSlot } from "./SnapContent"

function StageView({ view }: { view: OpenView }) {
  const drag = useDetachDrag({ subject: view.id, id: view.id }, (rect) => floatView(view.id, rect))
  const kind = snapViewKind(view.kind)
  if (!kind) return null
  return <>
    {/* A bar would cut across an endless drawing: Escape closes it */}
    <div className={cn(kind.isCanvas && BARLESS_CLASS)}>
      <SnapBar view={view} kind={kind} onPress={drag} leading={<BarButton icon={ArrowLeft} label="Back to the chat" onClick={() => closeView(view.id)} />}>
        <BarButton icon={PictureInPicture2} label={`Float ${kind.noun}`} onClick={() => floatView(view.id)} />
      </SnapBar>
    </div>
    <SnapSlot id={view.id} />
  </>
}

/** `children` with the enclosing tab's stage over them. The box around needs a position. */
export function Stage({ children }: { children: ReactNode }) {
  const tabId = useTabId()
  const isOfTab = (view: OpenView) => view.isStage === true && tabId !== null && view.dockedIn === tabId
  const open = useStore(openViews, (views) => views.find(isOfTab))
  const leaving = useStore(leavingStages, (views) => views.find(isOfTab))
  const view = open ?? leaving
  const Center = view && snapViewKind(view.kind)?.isCanvas ? CenterCanvas : CenterCard
  useEffect(() => tabId === null ? undefined : holdLeavingStages(tabId), [tabId])
  return <>
    {/* Not `hidden`: the chat keeps its size and scroll position */}
    <div className={cn("flex min-h-0 min-w-0 flex-1 flex-col", CENTER_SURFACE_CLASS)} inert={open !== undefined}>{children}</div>
    {view && (
      <Center label="Stage" isOpen={open !== undefined} onShut={() => { if (tabId !== null) endLeavingStage(tabId) }}>
        <StageView key={view.id} view={view} />
      </Center>
    )}
  </>
}
