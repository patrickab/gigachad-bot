// Lays out a LaTeX document or notebook: its page or its editor in the center, its chat beside it in the right panel.
"use client"

import { useRef, useState, type ReactNode } from "react"
import { FileText, Terminal } from "lucide-react"
import { PanelToggleButton } from "@/components/ui/PanelToggleButton"
import { PillTabs } from "@/components/ui/PillTabs"
import { BARRIER_TOP, BARRIER_TOP_PX } from "@/components/ui/top-bar/TopBarFit"
import { InTopBar } from "@/components/ui/top-bar/TopBarSlots"
import { useTabActive } from "@/contexts/TabContext"
import { useOwnerPanel } from "@/features/editor/FilePanel"
import type { PiCatalogProps } from "@/features/pi/PiTopBar"
import { useEventListener } from "@/hooks/useEventListener"
import { cn, isAltOnly } from "@/lib/utils"
import { DocumentChat } from "./DocumentChat"
import type { WorkbenchChatState } from "./WorkbenchChat"
import { PageResizeHandles, usePaneLayout, type PaneLayout } from "./WorkbenchSplit"

export type DocumentPart = "render" | "editor"

/** Leaves the document the larger share, the edge can be dragged. */
const CHAT_WIDTH_PX = 360
const PAGE_BOTTOM_PX = 20

/** `actions` by the digit that runs each with Alt. */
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

/** One half of the document. Out of view it keeps its size, so Neovim goes on and the page is neither drawn anew nor scrolled back. */
function Half({ isShown, className, children }: { isShown: boolean; className?: string; children: ReactNode }) {
  return <div className={cn("absolute inset-0", className, !isShown && "invisible")}>{children}</div>
}

const viewLabel = (Icon: typeof FileText, text: string) => <span className="flex items-center gap-1.5"><Icon aria-hidden className="h-3.5 w-3.5" />{text}</span>

/** Which half of document `key` shows. Another document opens on its page. */
export function useDocumentView(key: string): [view: DocumentPart, setView: (view: DocumentPart) => void] {
  const [chosen, setChosen] = useState<{ key: string; view: DocumentPart }>({ key, view: "render" })
  return [chosen.key === key ? chosen.view : "render", (view) => setChosen({ key, view })]
}

/** The chat beside document `key`, open until the user closes it there. */
export function useDocumentChatPanel(key: string) {
  const panel = useOwnerPanel()
  const [closedKey, setClosedKey] = useState<string | null>(null)
  const isOpen = closedKey !== key
  const open = () => panel.open(() => setClosedKey(null))
  const close = () => setClosedKey(key)
  // Open but covered by another tab, or put away with the panel, it comes to the front first
  return { isOpen, open, close, toggle: isOpen && panel.isShown ? close : open }
}

/** Shows one half of the document at a time, `view`. Pages may run on under the top bar, the editor takes all the room below it. */
export function DocumentFrame({ view: chosenView, onViewChange, renderName, editor, renderPane, status, tools, chat, chatPanel, modelProps }: {
  /** Ignored without an editor, which shows `render`. */
  view: DocumentPart
  onViewChange: (view: DocumentPart) => void
  /** What the rendered half is called, e.g. "PDF". */
  renderName: string
  /** Null: there is no editor to show. */
  editor: ReactNode | null
  renderPane: (layout: PaneLayout) => ReactNode
  /** What the document says of itself, e.g. its build. */
  status?: ReactNode
  /** What is rarely needed: the top bar unfolds it on demand. */
  tools?: ReactNode
  chat: WorkbenchChatState
  chatPanel: ReturnType<typeof useDocumentChatPanel>
  modelProps: PiCatalogProps
}) {
  const hasEditor = editor !== null
  const view = hasEditor ? chosenView : "render"
  const areaRef = useRef<HTMLDivElement>(null)
  const { layout, resize } = usePaneLayout(areaRef)
  useWorkbenchKeys(useTabActive(), {
    1: chatPanel.toggle,
    2: () => onViewChange("render"),
    ...(hasEditor && { 3: () => onViewChange("editor") }),
  })
  const views = [
    { value: "render" as const, ariaLabel: `${renderName} (Alt+2)`, label: viewLabel(FileText, renderName) },
    { value: "editor" as const, ariaLabel: "Editor (Alt+3)", label: viewLabel(Terminal, "Editor") },
  ]

  return (
    <div ref={areaRef} className="relative h-full min-w-0">
      {hasEditor && <Half isShown={view === "editor"} className={cn("inset-x-5 bottom-5 flex flex-col", BARRIER_TOP)}>{editor}</Half>}
      <Half isShown={view === "render"}>
        {renderPane({ ...layout, top: BARRIER_TOP_PX, bottom: PAGE_BOTTOM_PX })}
        <PageResizeHandles layout={layout} resize={resize} />
      </Half>
      {chatPanel.isOpen
        ? <DocumentChat {...chat} width={CHAT_WIDTH_PX} modelProps={modelProps} onClose={chatPanel.close} />
        : <InTopBar name="openChat"><PanelToggleButton open={false} onClick={chatPanel.open} openLabel="Open chat (Alt+1)" closeLabel="Close chat" /></InTopBar>}
      <InTopBar name="documentStatus">{status}</InTopBar>
      {hasEditor && <InTopBar name="documentView"><PillTabs options={views} value={view} onChange={onViewChange} /></InTopBar>}
      <InTopBar name="documentActions">{tools}</InTopBar>
    </div>
  )
}
