/**
 * The layout of a workbench: Neovim's page, the rendered pane, the chat drawer and their top-bar controls; works with ./WorkbenchSplit.
 * - Invariant: a hidden pane stays mounted, so Neovim keeps its session
 * - Trap: the side padding sits outside the measured area, the size measurement reads the content box
 */
"use client"

import { useRef, type ReactNode } from "react"
import { roundedPageClip } from "@/components/ui/top-bar/TopBarFit"
import { TopBarPill } from "@/components/ui/top-bar/TopBar"
import { InTopBar } from "@/components/ui/top-bar/TopBarSlots"
import { cn } from "@/lib/utils"
import { PageResizeHandles, WorkbenchViewSwitch, usePaneLayout, type PaneLayout, type WorkbenchView } from "./WorkbenchSplit"

/**
 * The workbench layout: Neovim's page and the rendered pane share the width, top and bottom edge, the chat drawer on the right.
 *
 * - A single pane's page can be resized by dragging its edges (`PageResizeHandles`), split view keeps both at the default width
 * - A hidden pane stays mounted, so Neovim keeps its session and the pane its state
 * - The rendered pane scrolls inside its box, below the top bar, so both panes keep the same height. The box clips to the page's width with the pages' rounded corners, so a page cut at the box's edge keeps them
 * - The view switch and `status` render into the top bar's `workbenchStatus` slot, `center` into its `center` slot, lifted off the bar with `raised`
 * - The owner holds the view (`useWorkbenchView`), so it can bring a hidden pane back itself
 */
export function WorkbenchFrame({ view: workbenchView, onViewChange, editor, renderPane, chat, status, center, raised = false }: {
  /** The chosen view, `render` whatever it is without an editor. */
  view: WorkbenchView
  onViewChange: (view: WorkbenchView) => void
  /** Neovim's page content. Null: no editor pane, no view switch, the pane takes the width. */
  editor: ReactNode | null
  /** The rendered pane, laid out against Neovim's page inside a box of the page's height (`top` and `bottom` are 0). */
  renderPane: (layout: PaneLayout) => ReactNode
  /** The chat drawer, `<WorkbenchChat .../>`. */
  chat: ReactNode
  /** After the view switch in the `workbenchStatus` top-bar slot. */
  status?: ReactNode
  /** Controls in the `center` top-bar slot. */
  center?: ReactNode
  /** Lift the status and center pills off the bar (`chip-raised`), like the notebook's controls. */
  raised?: boolean
}) {
  const hasEditor = editor !== null
  const view = hasEditor ? workbenchView : "render"
  const splitRef = useRef<HTMLDivElement>(null)
  const { layout, resize } = usePaneLayout(splitRef, view)

  return (
    <div className="flex h-full">
      {/* The padding sits outside the measured area: `useElementSize` reads the content box */}
      <div className={cn("flex min-w-0 flex-1", hasEditor && "px-2.5")}>
        <div ref={splitRef} className="relative flex min-w-0 flex-1">
          {hasEditor && (
            <div className={cn("min-w-0 flex-1", view === "render" && "hidden")}>
              <PanePage layout={layout}>{editor}</PanePage>
            </div>
          )}
          <div
            className={cn("relative min-w-0 flex-1", view === "editor" && "hidden")}
            style={{ marginTop: layout.top, height: layout.height, clipPath: roundedPageClip(`${layout.width}px`) }}
          >
            {renderPane({ ...layout, top: 0, bottom: 0 })}
          </div>
          {resize && <PageResizeHandles layout={layout} resize={resize} />}
        </div>
      </div>
      {chat}
      {(hasEditor || status != null) && (
        <InTopBar name="workbenchStatus">
          <TopBarPill raised={raised}>
            {hasEditor && <WorkbenchViewSwitch view={workbenchView} onChange={onViewChange} />}
            {status}
          </TopBarPill>
        </InTopBar>
      )}
      {center != null && (
        <InTopBar name="center">
          <TopBarPill raised={raised}>{center}</TopBarPill>
        </InTopBar>
      )}
    </div>
  )
}

/** A page of the split: `layout.width` wide and `layout.height` tall below the top bar, centered in its pane. Neovim's and the notebook's, so both sides line up. */
export function PanePage({ layout, children }: { layout: PaneLayout; children: ReactNode }) {
  return (
    <div className="flex h-full min-w-0 flex-col items-center">
      <div className="flex flex-col" style={{ marginTop: layout.top, width: layout.width, height: layout.height }}>
        {children}
      </div>
    </div>
  )
}

/** A quiet centered note in Neovim's page ("Loading…", load errors, "Neovim is not enabled."). */
export function EditorNote({ children }: { children: ReactNode }) {
  return <div className="flex min-h-0 flex-1 items-center justify-center text-xs text-ink-faint">{children}</div>
}

/** A notice in the top bar's status, e.g. why something beside the editor did not work. */
export function WorkbenchNotice({ children }: { children: ReactNode }) {
  return <span role="alert" className="truncate px-1 text-[11px] text-danger">{children}</span>
}
