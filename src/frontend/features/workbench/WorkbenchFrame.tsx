// Lays out a workbench: chat and rendered pane in the center and the left sidebar, the editor in the right panel or joined with the rendered pane.
"use client"

import { useEffect, useEffectEvent, useLayoutEffect, useRef, useState, type ReactNode } from "react"
import { ArrowLeftRight, PanelLeftOpen, Terminal } from "lucide-react"
import { centerYield, isResizing, leftCover, rightPanel, SNAP_OUT_PX } from "@/components/ui/center"
import { IconButton } from "@/components/ui/IconButton"
import { SIDEBAR_CARD_CLASS } from "@/components/ui/SidePanel"
import { SidebarTakeoverContent, useSidebarTakeover } from "@/components/ui/SidebarTakeover"
import { roundedPageClip } from "@/components/ui/top-bar/TopBarFit"
import { InSnapBar, OwnSnapContent, SnapSlot } from "@/components/ui/snap-view/SnapContent"
import { InTopBar, TopBarSlot } from "@/components/ui/top-bar/TopBarSlots"
import { useTabActive } from "@/contexts/TabContext"
import { FilePanel } from "@/features/editor/FilePanel"
import { useElementSize } from "@/hooks/useElementSize"
import { useEventListener } from "@/hooks/useEventListener"
import { useStore } from "@/hooks/useStore"
import { trackPointer } from "@/lib/pointer"
import { cn, isAltOnly } from "@/lib/utils"
import { centered, isJoined, reservedForEditor, swapped, withEditor, withoutChat, withSidebar, type DocumentPart, type WorkbenchPlaces } from "./arrangement"
import type { ChatPlace } from "./WorkbenchChat"
import type { WorkbenchSnap } from "./snapWorkbenchView"
import { FILLED_HEIGHT, useScaledWhileResizing } from "./useScaledWhileResizing"
import { JoinedHalves } from "./JoinedHalves"
import { FramedViewSwitch, PageResizeHandles, usePaneLayout, type FramedView, type PaneLayout } from "./WorkbenchSplit"

/** A half of the document, mounted once and moved between its places. Beside the center it fills its place without a card. */
function DocumentHalf({ id, part, centerLayout, children }: {
  id: string
  part: DocumentPart
  /** Null while it lies beside the center or nowhere. */
  centerLayout: PaneLayout | null
  children: (layout: PaneLayout) => ReactNode
}) {
  const box = useRef<HTMLDivElement>(null)
  const { width, height } = useElementSize(box)
  useScaledWhileResizing(box, centerLayout === null)
  // Out of view it measures nothing: it keeps its size, so the PDF is not drawn anew
  const [seen, setSeen] = useState({ width, height })
  if (width > 0 && (width !== seen.width || height !== seen.height)) setSeen({ width, height })
  const layout = centerLayout ?? { ...seen, top: 0, bottom: 0, isFramed: true }
  return (
    <OwnSnapContent id={id} isInFrame={false}>
      <div ref={box} data-workbench-part={part} className="relative flex min-h-0 flex-1 flex-col">{children(layout)}</div>
    </OwnSnapContent>
  )
}

/** The hand still holds the edge that snapped: pulled back in the same drag, `undo` runs. */
function undoOnPullBack(side: "left" | "right", undo: () => void) {
  const outward = side === "left" ? -1 : 1
  let furthestIn: number | null = null
  const stop = trackPointer((moved) => {
    const position = outward * moved.clientX
    furthestIn = Math.min(furthestIn ?? position, position)
    if (position - furthestIn < SNAP_OUT_PX) return
    stop()
    undo()
  }, () => {})
}

/** Alt+1 puts the chat in the center, Alt+2 the document, Alt+3 opens and closes the editor, Alt+4 puts the chat away and brings it back beside the document. */
function useWorkbenchKeys(isActive: boolean, actions: Record<string, () => void>) {
  useEventListener("window", "keydown", (event) => {
    const run = isAltOnly(event) ? actions[event.key] : undefined
    if (!run) return
    // Neovim has the focus most of the time and would take the key
    event.preventDefault()
    event.stopPropagation()
    run()
  }, { active: isActive, capture: true })
}

/**
 * The parts of a workbench where `places` puts them. The document's halves stay mounted wherever they go, also out of view.
 * A document that left the tab (`snap.isFramed`) shows one half in its frame, the tab then shows the chat alone.
 */
export function WorkbenchFrame({ places, framedView, onFramedViewChange, title, editor: renderEditor, renderPane, renderChat, status, editorActions, snap }: {
  places: WorkbenchPlaces
  framedView: FramedView
  onFramedViewChange: (view: FramedView) => void
  title: string
  /** Neovim's page content. Null: there is no editor to open. */
  editor: ((layout: PaneLayout) => ReactNode) | null
  /** Draws inside a box of Neovim's page height, so `top` and `bottom` are 0. */
  renderPane: (layout: PaneLayout) => ReactNode
  renderChat: (place: ChatPlace) => ReactNode
  /** What the document says of itself, e.g. its build. It stays with the document. */
  status?: ReactNode
  /** Controls that write into the editor, shown with it. */
  editorActions?: ReactNode
  snap: WorkbenchSnap
}) {
  const { arrange, arrangement } = places
  const { center, isEditorOpen, sidebar } = arrangement
  const { isFramed } = snap
  const isTabActive = useTabActive()
  const hasEditor = renderEditor !== null
  const isDocumentCentered = !isFramed && center === "render"
  const isJoinedInCenter = !isFramed && isJoined(arrangement)
  const framedPart = isFramed ? (hasEditor ? framedView : "render") : null
  const rootRef = useRef<HTMLDivElement>(null)
  const areaRef = useRef<HTMLDivElement>(null)
  const { layout, resize } = usePaneLayout(areaRef, isFramed)
  const halfId = (part: DocumentPart) => `${snap.id}:${part}`

  const claim = useSidebarTakeover(rootRef, isTabActive && !isFramed, isDocumentCentered ? "chat" : "content", undefined, reservedForEditor(isEditorOpen))
  const isSidebarPartShown = claim === null || (claim.isOpen && claim.isCovering)
  /** The closed sidebar's button in the window's corner stands for the chat then. */
  const isChatInCorner = isDocumentCentered && claim !== null && !claim.isOpen && claim.isCovering
  const followSidebarWish = useEffectEvent(() => claim?.show({ isOpen: sidebar.isOpen, isCovering: true }))
  useLayoutEffect(() => { followSidebarWish() }, [sidebar.request, arrange])

  // The user asked for the chat: without room for all three the editor gives way. What the chat needs is only known once its bar is filled
  const isChatAsked = useRef(false)
  useEffect(() => isResizing.subscribe(() => { isChatAsked.current = false }), [])
  // Document or editor pushed over the chat take the center in one motion
  const isChatCentered = isTabActive && !isFramed && center === "chat"
  const centerChat = () => {
    isChatAsked.current = true
    arrange((from) => centered("chat", from))
  }
  const joinWhileHeld = useEffectEvent((side: "left" | "right") => {
    arrange(withoutChat)
    undoOnPullBack(side, centerChat)
  })
  useLayoutEffect(() => {
    if (!isChatCentered) return
    centerYield.set((side) => joinWhileHeld(side))
    return () => centerYield.set(null)
  }, [isChatCentered])
  // They also do without room left for the chat
  const isDocumentCovering = useStore(leftCover, (cover) => cover?.isCovering === true)
  const isEditorCovering = useStore(rightPanel, (cover) => cover !== null && cover.isCovering && cover.isOwnerShown)
  const isChatCovered = isChatCentered && ((isSidebarPartShown && isDocumentCovering) || (isEditorOpen && isEditorCovering))
  useEffect(() => {
    if (!isChatCovered) return
    // The sidebars settle in several renders after a rearrangement, one of them may cover for a moment
    const settled = setTimeout(() => arrange((from) => isChatAsked.current && from.isEditorOpen ? withEditor(false, from) : withoutChat(from)))
    return () => clearTimeout(settled)
  }, [isChatCovered, arrange])

  // A document opens with its editor. Another notebook in the tab keeps this mounted and brings its own `arrange`
  const openEditor = useEffectEvent(() => arrange((from) => withEditor(true, from)))
  useLayoutEffect(() => { if (hasEditor) openEditor() }, [hasEditor, arrange])

  const setEditorOpen = (isOpen: boolean) => {
    isChatAsked.current = false
    arrange((from) => withEditor(isOpen, from))
  }
  useWorkbenchKeys(isTabActive && !isFramed, {
    1: centerChat,
    2: () => arrange((from) => centered("render", from)),
    ...(hasEditor && { 3: () => setEditorOpen(!isEditorOpen) }),
    4: () => arrange((from) => from.center === "chat" ? withoutChat(from) : withSidebar(!isSidebarPartShown, from)),
  })

  const halves = <>
    {renderEditor && (
      <DocumentHalf id={halfId("editor")} part="editor" centerLayout={framedPart === "editor" ? layout : null}>
        {(place) => <PanePage layout={place}>{renderEditor(place)}</PanePage>}
      </DocumentHalf>
    )}
    <DocumentHalf id={halfId("render")} part="render" centerLayout={(isDocumentCentered && !isJoinedInCenter) || framedPart === "render" ? layout : null}>
      {(place) => (
        // Clipped with the pages' rounded corners, so a page cut at the box's edge keeps them
        <div className="relative min-w-0" style={{ marginTop: place.top, height: `var(${FILLED_HEIGHT}, ${place.height}px)`, clipPath: place.isFramed ? undefined : roundedPageClip(`${place.width}px`) }}>
          {renderPane({ ...place, top: 0, bottom: 0 })}
        </div>
      )}
    </DocumentHalf>
  </>

  return (
    <div ref={rootRef} className="flex h-full">
      {!isFramed && <SnapSlot id={snap.id} className="relative min-w-0 flex-1" />}
      <OwnSnapContent id={snap.id} isInFrame={isFramed}>
        {/* In here wherever they show, so a half in the document's window takes that window's keys as its own */}
        {halves}
        {/* In the center the document has the look and place of the sidebars, its last line is its bar */}
        <div className={cn("flex min-h-0 min-w-0 flex-1 flex-col", isDocumentCentered && "mx-5 mb-5 mt-3.5", isDocumentCentered && !isJoinedInCenter && `${SIDEBAR_CARD_CLASS} overflow-hidden`)}>
          <div ref={areaRef} className="relative flex min-w-0 flex-1">
            {isFramed ? framedPart && <SnapSlot id={halfId(framedPart)} className="min-w-0 flex-1" />
              : isJoinedInCenter ? (
                <JoinedHalves onTear={centerChat}
                  document={<><SnapSlot id={halfId("render")} /><DocumentFooter status={status} hasTabControls isJoined /></>}
                  editor={<><SnapSlot id={halfId("editor")} /><DocumentFooter actions={editorActions} isJoined /></>} />
              )
              : isDocumentCentered ? <SnapSlot id={halfId("render")} className="min-w-0 flex-1" />
              : <div data-workbench-part="chat" className="relative flex min-w-0 flex-1">{renderChat("center")}</div>}
            {isDocumentCentered && !isJoinedInCenter && resize && <PageResizeHandles layout={layout} resize={resize} />}
          </div>
          {isDocumentCentered && !isJoinedInCenter && <DocumentFooter status={status} hasTabControls />}
        </div>
        {isFramed && <DocumentFooter status={status} actions={editorActions} />}
      </OwnSnapContent>
      {isFramed && renderChat("center")}
      {isFramed && hasEditor && <InSnapBar id={snap.id}><FramedViewSwitch view={framedView} onChange={onFramedViewChange} /></InSnapBar>}
      {!isFramed && claim && (
        <SidebarTakeoverContent claim={claim} title={isDocumentCentered ? "Chat" : title}>
          {isDocumentCentered ? <div data-workbench-part="chat" className="flex min-h-0 flex-1 flex-col">{renderChat("left")}</div> : <>
            <SnapSlot id={halfId("render")} />
            <DocumentFooter status={status} hasTabControls={isSidebarPartShown} />
          </>}
        </SidebarTakeoverContent>
      )}
      {!isFramed && hasEditor && isEditorOpen && !isJoinedInCenter && (
        <FilePanel label="Editor" onClose={() => setEditorOpen(false)} actions={editorActions}><SnapSlot id={halfId("editor")} /></FilePanel>
      )}
      {!isFramed && (
        <InTopBar name="workbenchTools">
          {!isSidebarPartShown && !isChatInCorner && <IconButton icon={PanelLeftOpen} label={isDocumentCentered ? "Show the chat" : "Show the document"} onClick={() => arrange((from) => withSidebar(true, from))} />}
          <IconButton icon={ArrowLeftRight} label={isDocumentCentered ? "Chat in the center (Alt+1)" : "Document in the center (Alt+2)"} onClick={() => isDocumentCentered ? centerChat() : arrange(swapped)} />
          {hasEditor && <IconButton icon={Terminal} label={`${isEditorOpen ? "Close" : "Open"} editor (Alt+3)`} onClick={() => setEditorOpen(!isEditorOpen)} />}
        </InTopBar>
      )}
    </div>
  )
}

/** The line below a document. In the tab it also holds the controls of the document's layout. */
function DocumentFooter({ status, actions, hasTabControls = false, isJoined = false }: { status?: ReactNode; actions?: ReactNode; hasTabControls?: boolean; isJoined?: boolean }) {
  // An empty half keeps the same bottom line as its joined neighbour.
  if (!isJoined && status == null && actions == null && !hasTabControls) return null
  return (
    <div data-frame-footer className="flex h-7 shrink-0 items-center gap-2 border-t border-divider bg-surface pl-2 pr-6">
      {status}
      {hasTabControls && <TopBarSlot name="documentControls">{(ref) => <div ref={ref} className="ml-auto flex shrink-0 items-center" />}</TopBarSlot>}
      {actions != null && <div className="ml-auto flex items-center">{actions}</div>}
    </div>
  )
}

/** A page sized by `layout` and centered in its pane. */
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
