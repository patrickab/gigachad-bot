// A diagram with the details of what is selected: a side panel right of it in a wide box, a bottom sheet below it in a narrow one.
// - Decides by its own box's width, so it fits a sidebar, a phone and a full window alike
// - One element tree for both layouts: the diagram and the details never remount when the panel opens, closes or changes side
// - The diagram's box takes its final size at once and only the panel eases, so a card revealed right after selecting lands
//   where it stays visible
// - A closed panel keeps the last details mounted, hidden and inert, until others are given; key them by item to start afresh
// - The scroll area takes over the details' key: another item's details start at the top, a live update stays where it was read
// - Escape is heard inside this box only, and while the panel is open nothing around the box sees it; the menus and select lists of components/ui keep it to themselves while open, any
//   other inner part that closes on Escape stops the event or prevents its default
// - The focus stays in the panel when the control holding it goes, e.g. a link that leads to another item, so that Escape
//   still arrives here
// - Closing gives the focus back to the diagram; a feature whose details lead from item to item names the last one with `focusAfterClose`
// Works with components/ui/SidePanel.tsx (card, sheet, scroll area); the feature supplies the diagram and the details.
"use client"

import { isValidElement, useLayoutEffect, useRef, useState, type FocusEvent, type KeyboardEvent, type ReactElement, type ReactNode } from "react"
import { X } from "lucide-react"
import { IconButton } from "@/components/ui/IconButton"
import { SidePanel, SidePanelScroll } from "@/components/ui/SidePanel"
import { useElementSize } from "@/hooks/useElementSize"
import { useEscapeWithin } from "@/hooks/useEscapeLayer"
import { cn, isTerminalKeyEvent } from "@/lib/utils"

/** From this box width on, the details sit beside the diagram. */
const SIDE_PANEL_MIN_BOX_PX = 672
const PANEL_WIDTH_PX = 320
/** The side panel's width with its gap to the box's edge, the room it takes from the diagram. */
const PANEL_ROOM_PX = PANEL_WIDTH_PX + 20
const SHEET_HEIGHT_SHARE = 0.5

interface DiagramDetailsProps {
  /** The diagram: a `DiagramSurface` with whatever the feature puts around it. */
  children: ReactNode
  /** Null closes the panel. */
  details: ReactNode | null
  title?: ReactNode
  /** What can be done with the selected item, shown beside the close button. */
  actions?: ReactNode
  onClose: () => void
  /** Accessible name of the panel. */
  label: string
  /** What in the diagram gets the focus when the panel closes; without it, or for null, the element that had it last. */
  focusAfterClose?: (diagram: HTMLElement) => HTMLElement | null
}

type PanelContent = Pick<DiagramDetailsProps, "details" | "title" | "actions">

/** The given content while there are details, afterwards the last one that had any. */
function useLastShownContent({ details, title, actions }: PanelContent): PanelContent {
  const [lastShown, setLastShown] = useState<PanelContent>({ details, title, actions })
  const isUnchanged = lastShown.details === details && lastShown.title === title && lastShown.actions === actions
  if (details === null || isUnchanged) return lastShown
  const content = { details, title, actions }
  setLastShown(content)
  return content
}

/**
 * Keeps the focus inside the box while the panel changes.
 *
 * - Closing brings it to what `focusAfterClose` names, else back to where it last was in the diagram, else to the diagram's surface
 * - New `content` without the control that was focused in the panel hands it to the panel's header
 */
function useFocusKeeping(isOpen: boolean, content: PanelContent, focusAfterClose: DiagramDetailsProps["focusAfterClose"]) {
  const diagramRef = useRef<HTMLDivElement>(null)
  const panelRef = useRef<HTMLElement>(null)
  const headerRef = useRef<HTMLElement>(null)
  const lastFocused = useRef<HTMLElement | null>(null)
  const lastFocusedInPanel = useRef<HTMLElement | null>(null)

  useLayoutEffect(() => {
    const isFocusLost = lastFocusedInPanel.current?.isConnected === false && document.activeElement === document.body
    if (isOpen && isFocusLost) headerRef.current?.focus({ preventScroll: true })
  }, [isOpen, content])

  useLayoutEffect(() => {
    const hasPanelFocus = panelRef.current?.contains(document.activeElement)
    if (isOpen || !hasPanelFocus) return
    const diagram = diagramRef.current
    if (diagram === null) return
    const lastFocusedInDiagram = lastFocused.current?.isConnected ? lastFocused.current : null
    const target = focusAfterClose?.(diagram) ?? lastFocusedInDiagram ?? diagram.querySelector<HTMLElement>("[tabindex='0']")
    target?.focus({ preventScroll: true })
    // eslint-disable-next-line react-hooks/exhaustive-deps -- only closing moves the focus, not another function
  }, [isOpen])

  const rememberFocus = (event: FocusEvent<HTMLElement>) => { lastFocused.current = event.target }
  const rememberPanelFocus = (event: FocusEvent<HTMLElement>) => { lastFocusedInPanel.current = event.target }
  return { diagramRef, panelRef, headerRef, rememberFocus, rememberPanelFocus }
}

/** Lays a diagram out with the details of what is selected; fills its parent's box. */
export function DiagramDetails({ children, details, title, actions, onClose, label, focusAfterClose }: DiagramDetailsProps): ReactElement {
  const isOpen = details !== null
  const content = useLastShownContent({ details, title, actions })
  const boxRef = useRef<HTMLDivElement>(null)
  const box = useElementSize(boxRef)
  const { diagramRef, panelRef, headerRef, rememberFocus, rememberPanelFocus } = useFocusKeeping(isOpen, content, focusAfterClose)

  useEscapeWithin(boxRef, isOpen)

  const itemKey = isValidElement(content.details) ? content.details.key : null
  const isSheet = box.width < SIDE_PANEL_MIN_BOX_PX
  const sheetHeight = Math.round(box.height * SHEET_HEIGHT_SHARE)
  const panelRoom = isSheet ? { height: isOpen ? sheetHeight : 0 } : { width: isOpen ? PANEL_ROOM_PX : 0 }

  const closeOnEscape = (event: KeyboardEvent) => {
    const isHandledInside = event.defaultPrevented || event.nativeEvent.isComposing || isTerminalKeyEvent(event.nativeEvent)
    if (event.key !== "Escape" || !isOpen || isHandledInside) return
    event.preventDefault()
    event.stopPropagation()
    onClose()
  }

  return (
    // Clipped, not hidden: a hidden overflow could still be scrolled by moving the focus into the easing panel.
    // Its own font: a drawing canvas around the diagram sets the handwriting one
    <div ref={boxRef} onKeyDown={closeOnEscape} className={cn("flex h-full w-full min-w-0 overflow-clip font-sans", isSheet && "flex-col")}>
      <div ref={diagramRef} onFocus={rememberFocus} className="relative min-h-0 min-w-0 flex-1">{children}</div>
      <div onFocus={rememberPanelFocus} style={panelRoom} className={cn("relative z-10 flex shrink-0 justify-end", isSheet && "items-end")}>
        <SidePanel ref={panelRef} side="right" open={isOpen} width={PANEL_WIDTH_PX} label={label}
          sheet={isSheet ? { height: sheetHeight, onDismiss: onClose } : undefined}>
          <header ref={headerRef} tabIndex={-1} className="flex h-11 shrink-0 items-center gap-1 pl-4 pr-2 outline-none pointer-coarse:pr-0">
            <div className="min-w-0 flex-1 truncate text-sm font-medium">{content.title}</div>
            {/* Above the sheet's grip, which covers the header */}
            <div className="relative z-20 flex shrink-0 items-center gap-1">
              {content.actions}
              <IconButton icon={X} label="Close details" onClick={onClose} className="pointer-coarse:h-11 pointer-coarse:w-11" />
            </div>
          </header>
          <SidePanelScroll key={itemKey} className="px-4 pb-4 pt-1">{content.details}</SidePanelScroll>
        </SidePanel>
      </div>
    </div>
  )
}
