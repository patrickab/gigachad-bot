// The middle of a tab: a view opened on its stage covers the chat, which stays mounted beneath and cannot be reached meanwhile.
"use client"

import type { ReactNode } from "react"
import { ArrowLeft, PictureInPicture2 } from "lucide-react"
import { useTabId } from "@/contexts/TabContext"
import { useStore } from "@/hooks/useStore"
import { cn } from "@/lib/utils"
import { snapViewKind } from "./defineSnapView"
import { useDetachDrag } from "./detachDrag"
import { closeView, floatView, openViews, type OpenView } from "./openViews"
import { BarButton, SnapBar } from "./SnapBar"
import { SnapSlot } from "./SnapContent"

function StageView({ view }: { view: OpenView }) {
  const drag = useDetachDrag({ subject: view.id, id: view.id }, (rect) => floatView(view.id, rect))
  const kind = snapViewKind(view.kind)
  if (!kind) return null
  return (
    <section aria-label="Stage" className="absolute inset-0 flex flex-col bg-surface">
      <SnapBar view={view} kind={kind} onPress={drag} leading={<BarButton icon={ArrowLeft} label="Back to the chat" onClick={() => closeView(view.id)} />}>
        <BarButton icon={PictureInPicture2} label={`Float ${kind.noun}`} onClick={() => floatView(view.id)} />
      </SnapBar>
      <SnapSlot id={view.id} />
    </section>
  )
}

/** `children` with the enclosing tab's stage over them. The box around needs a position. */
export function Stage({ children }: { children: ReactNode }) {
  const tabId = useTabId()
  const view = useStore(openViews, (views) => views.find((open) => open.isStage && open.dockedIn === tabId))
  return <>
    {/* Not `hidden`: the chat keeps its size and scroll position */}
    <div className={cn("contents", view && "invisible")} inert={view !== undefined}>{children}</div>
    {view && <StageView key={view.id} view={view} />}
  </>
}
