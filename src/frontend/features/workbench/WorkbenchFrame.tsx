// The layout of a workbench: Neovim's page, the rendered pane, the chat drawer and their top-bar controls.
"use client"

import { useRef, type ReactNode } from "react"
import { roundedPageClip } from "@/components/ui/top-bar/TopBarFit"
import { TopBarPill } from "@/components/ui/top-bar/TopBar"
import { InSnapBar, OwnSnapContent, SnapSlot } from "@/components/ui/snap-view/SnapContent"
import { InTopBar } from "@/components/ui/top-bar/TopBarSlots"
import { cn } from "@/lib/utils"
import type { WorkbenchSnap } from "./snapWorkbenchView"
import { FramedViewSwitch, PageResizeHandles, WorkbenchViewSwitch, usePaneLayout, type PaneLayout, type WorkbenchView } from "./WorkbenchSplit"

/**
 * Neovim's page and the rendered pane side by side or alone, the chat drawer on the right. A hidden pane stays mounted.
 * A document that left the tab (`snap.isFramed`) shows one pane in its frame, the tab then shows `chat` alone.
 */
export function WorkbenchFrame({ view: workbenchView, onViewChange, editor, renderPane, chat, status, center, snap }: {
  /** Ignored without an editor, which shows `render`. */
  view: WorkbenchView
  onViewChange: (view: WorkbenchView) => void
  /** Neovim's page content. Null: no editor pane, no view switch, the pane takes the width. */
  editor: ReactNode | null
  /** Draws inside a box of Neovim's page height, so `top` and `bottom` are 0. */
  renderPane: (layout: PaneLayout) => ReactNode
  chat: ReactNode
  status?: ReactNode
  center?: ReactNode
  /** Without it the document cannot leave the tab. */
  snap?: WorkbenchSnap
}) {
  const isFramed = snap?.isFramed ?? false
  const hasEditor = editor !== null
  const view = hasEditor ? workbenchView : "render"
  const splitRef = useRef<HTMLDivElement>(null)
  const { layout, resize } = usePaneLayout(splitRef, view, isFramed)

  const document = (
      // The padding sits outside the measured area: `useElementSize` reads the content box
      <div className={cn("flex min-h-0 min-w-0 flex-1", hasEditor && !isFramed && "px-2.5")}>
        <div ref={splitRef} className="relative flex min-w-0 flex-1">
          {hasEditor && (
            <div className={cn("min-w-0 flex-1", view === "render" && "hidden")}>
              <PanePage layout={layout}>{editor}</PanePage>
            </div>
          )}
          {/* Clipped with the pages' rounded corners, so a page cut at the box's edge keeps them */}
          <div
            className={cn("relative min-w-0 flex-1", view === "editor" && "hidden")}
            style={{ marginTop: layout.top, height: layout.height, clipPath: isFramed ? undefined : roundedPageClip(`${layout.width}px`) }}
          >
            {renderPane({ ...layout, top: 0, bottom: 0 })}
          </div>
          {resize && <PageResizeHandles layout={layout} resize={resize} />}
        </div>
      </div>
  )

  return (
    <div className="flex h-full">
      {snap ? <>
        {!isFramed && <SnapSlot id={snap.id} className="relative min-w-0 flex-1" />}
        <OwnSnapContent id={snap.id} isInFrame={isFramed}>
          {document}
          {isFramed && (status != null || center != null) && (
            <div data-frame-footer className="flex h-7 shrink-0 items-center gap-2 border-t border-divider bg-surface pl-2 pr-6">
              {status}
              {center != null && <div className="ml-auto flex items-center">{center}</div>}
            </div>
          )}
        </OwnSnapContent>
        {isFramed && hasEditor && <InSnapBar id={snap.id}><FramedViewSwitch view={workbenchView} onChange={onViewChange} /></InSnapBar>}
      </> : document}
      {chat}
      {!isFramed && (hasEditor || status != null) && (
        <InTopBar name="workbenchStatus">
          <TopBarPill>
            {hasEditor && <WorkbenchViewSwitch view={workbenchView} onChange={onViewChange} />}
            {status}
          </TopBarPill>
        </InTopBar>
      )}
      {!isFramed && center != null && (
        <InTopBar name="center">
          <TopBarPill>{center}</TopBarPill>
        </InTopBar>
      )}
    </div>
  )
}

/** A page of the split, sized by `layout` and centered in its pane. */
export function PanePage({ layout, children }: { layout: PaneLayout; children: ReactNode }) {
  return (
    <div className="flex h-full min-w-0 flex-col items-center">
      <div className="flex flex-col" style={{ marginTop: layout.top, width: layout.width, height: layout.height }}>
        {children}
      </div>
    </div>
  )
}

/** A quiet centered note filling a page or chat. A parent that is no flex column needs `h-full`. */
export function EditorNote({ children, className, role }: { children: ReactNode; className?: string; role?: "status" }) {
  return <div role={role} className={cn("flex min-h-0 flex-1 items-center justify-center text-xs text-ink-faint", className)}>{children}</div>
}

export function WorkbenchNotice({ children }: { children: ReactNode }) {
  return <span role="alert" className="truncate px-1 text-[11px] text-danger">{children}</span>
}
