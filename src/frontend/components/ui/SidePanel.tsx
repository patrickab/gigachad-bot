// Sidebar primitives: `SidePanel`, a floating card anchored to a window edge whose width eases open and closed and can be
// dragged, and `SidePanelScroll`, its scroll area with a thin line at its top edge and an overlay thumb instead of the native scrollbar.
// - With `sheet` the same mounted panel lies at the bottom of its column and eases its height instead (components/diagram/DiagramDetails.tsx)
// - Every sidebar is a SidePanel with a SidePanelScroll for its scrolling content (.docs/ui.md)
// - The scroller's thumb is written to the DOM directly, so scrolling never re-renders the content
// - `scrollerRef` hands out the scrolling element itself (e.g. the Brainstorm panel saves and restores its `scrollTop`)
"use client"

import { useCallback, useEffect, useEffectEvent, useImperativeHandle, useLayoutEffect, useRef, useState, type CSSProperties, type ReactNode, type Ref } from "react"
import { animate, motion, useMotionValue, useReducedMotion, useTransform } from "framer-motion"
import { capturePointerDrag } from "@/lib/pointer"
import { cn } from "@/lib/utils"

const MIN_WIDTH = 200
const MAX_WIDTH = 600
/** Space between the card and the window edge it is anchored to. */
const GUTTER_PX = 20
/** Where an open card lies, as distances to the window's edges (`mt-3.5`, `mb-5` and the gutter below), for shapes that preview one. */
export const SIDE_CARD_INSET_PX = { top: 14, bottom: 20, side: GUTTER_PX }
const EASE_S = 0.2
/** A sheet let go below this share of its height closes, above it the sheet springs back. */
const SHEET_KEPT_SHARE = 0.75
/** A downward flick this fast closes a sheet however short it was. */
const SHEET_FLICK_PX_PER_MS = 0.5
const SHEET_FLICK_MIN_PX = 16

type Side = "left" | "right"

/** The panel as a bottom sheet of a flex column: `height` in px, `onDismiss` runs when its top edge was pulled down. */
export interface PanelSheet { height: number; onDismiss: () => void }

/** Look of a sidebar card, shared by every floating card that should read as a sidebar (the picker's finder too): the cards' fill, the panel shadow. */
export const SIDEBAR_CARD_CLASS = "rounded-2xl bg-surface shadow-[var(--shadow-panel)]"

/**
 * The card's extent (its width, a sheet's height) easing to `open ? extent : 0`, the content's extent, and the drag handlers for the inner edge and the sheet's top.
 *
 * - The content keeps its open width while the card eases, the card clips it, so it slides with the edge instead of reflowing
 * - A drag of the inner edge sets both at once and reports the final width through `onWidthChange`, external changes never fight it
 * - A sheet eases only opening and closing: it follows its box, and a switch between width and height, at once
 */
function usePanelExtent({ side, open, width, onWidthChange, maxWidth, onShut, sheet }: {
  side: Side
  open: boolean
  width: number
  onWidthChange: ((width: number) => void) | undefined
  maxWidth: number
  onShut: (() => void) | undefined
  sheet: PanelSheet | undefined
}) {
  const isSheet = sheet !== undefined
  const extent = sheet?.height ?? width
  const cardExtent = useMotionValue(open ? extent : 0)
  const contentExtent = useMotionValue(extent)
  const shown = useRef({ open, isSheet })
  /** Ends the running drag's listeners and body styles, null while not dragging. */
  const stopDrag = useRef<(() => void) | null>(null)
  const reduceMotion = useReducedMotion()
  const settled = useEffectEvent(() => { if (!open) onShut?.() })

  useEffect(() => {
    if (stopDrag.current) return
    const previous = shown.current
    shown.current = { open, isSheet }
    const isSheetInvolved = isSheet || previous.isSheet
    const isInstant = reduceMotion || (isSheetInvolved && previous.open === open)
    if (open) contentExtent.set(extent)
    const controls = animate(cardExtent, open ? extent : 0, { duration: isInstant ? 0 : EASE_S, ease: "easeOut", onComplete: () => settled() })
    return controls.stop
  }, [open, extent, isSheet, cardExtent, contentExtent, reduceMotion])
  // A drag cut short by unmounting (e.g. closing the tab) must not leave the app unselectable
  useEffect(() => () => stopDrag.current?.(), [])

  // Pointer capture keeps the drag on the handle while the pointer crosses an iframe (previews)
  const handleEdgePointerDown = useCallback((event: React.PointerEvent<HTMLDivElement>) => {
    if (event.button !== 0 || !onWidthChange) return
    event.preventDefault()
    const startX = event.clientX
    const startWidth = cardExtent.get()
    // The inner edge moves: rightward widens a left card, leftward a right one
    const direction = side === "left" ? 1 : -1
    const clamp = (px: number) => Math.min(maxWidth, Math.max(MIN_WIDTH, px))
    stopDrag.current = capturePointerDrag(event.currentTarget, event.pointerId, {
      pageCursor: "col-resize",
      onMove: (moved) => {
        const next = clamp(startWidth + direction * (moved.clientX - startX))
        cardExtent.set(next)
        contentExtent.set(next)
      },
      onEnd: () => {
        stopDrag.current = null
        onWidthChange(clamp(cardExtent.get()))
      },
    })
  }, [side, cardExtent, contentExtent, onWidthChange, maxWidth])

  const handleGripPointerDown = (event: React.PointerEvent<HTMLDivElement>) => {
    if (event.button !== 0 || !sheet) return
    event.preventDefault()
    const { height, onDismiss } = sheet
    const startY = event.clientY
    const startTime = event.timeStamp
    let isFlick = false
    stopDrag.current = capturePointerDrag(event.currentTarget, event.pointerId, {
      onMove: (moved) => {
        const pulled = Math.max(0, moved.clientY - startY)
        cardExtent.set(Math.max(0, height - pulled))
        isFlick = pulled >= SHEET_FLICK_MIN_PX && pulled / (moved.timeStamp - startTime) >= SHEET_FLICK_PX_PER_MS
      },
      onEnd: () => {
        stopDrag.current = null
        const isDismissed = isFlick || cardExtent.get() < height * SHEET_KEPT_SHARE
        // Springs back first: the owner may keep the sheet open, and closing takes the easing over from here
        animate(cardExtent, height, { duration: reduceMotion ? 0 : EASE_S, ease: "easeOut" })
        if (isDismissed) onDismiss()
      },
    })
  }

  return { cardExtent, contentExtent, handleEdgePointerDown, handleGripPointerDown }
}

/**
 * A sidebar card floating at the `side` edge of the window, the app's one sidebar shape.
 *
 * - Opens and closes by easing its width, the gutter to the edge and its opacity follow, the content slides with the edge
 * - Stays mounted while closed (state, scroll position and Neovim survive), then inert and hidden from assistive tech;
 *   `onShut` lets the owner stop costly content once it can no longer be seen
 * - `onWidthChange` makes the inner edge a drag handle between `MIN_WIDTH` and `maxWidth`, the owner keeps the width
 * - `sheet` lays it out as a bottom sheet as wide as its parent; it may come and go, the content stays mounted.
 *   Its top 44 px pull it down: what is to be pressed there needs `relative z-20`
 * - Scrolling content goes in a `SidePanelScroll`
 * - An area of its own for the find bar (`lib/findInPage.ts`)
 */
export function SidePanel({ side, open, width, onWidthChange, maxWidth = MAX_WIDTH, onShut, sheet, label, className, children, ref }: {
  side: Side
  open: boolean
  /** Open width in px. */
  width: number
  onWidthChange?: (width: number) => void
  maxWidth?: number
  /** Runs once the closing animation ended, when the content can no longer be seen. */
  onShut?: () => void
  /** Set: a bottom sheet instead of a side card, `side`, `width` and `onWidthChange` then do nothing. */
  sheet?: PanelSheet
  /** Accessible name of the panel landmark. */
  label?: string
  className?: string
  children: ReactNode
  ref?: Ref<HTMLElement>
}) {
  const { cardExtent, contentExtent, handleEdgePointerDown, handleGripPointerDown } = usePanelExtent({ side, open, width, onWidthChange, maxWidth, onShut, sheet })
  const gutter = useTransform(cardExtent, (px) => Math.min(GUTTER_PX, px))
  const gutterEdge = side === "left" ? "marginLeft" : "marginRight"
  return (
    <motion.aside
      ref={ref}
      aria-label={label}
      data-find-area
      aria-hidden={!open}
      inert={!open}
      // Both layouts name every property: motion leaves one that goes missing at its last value
      style={sheet ? { height: cardExtent, width: "100%", [gutterEdge]: 0 } : { height: "auto", width: cardExtent, [gutterEdge]: gutter }}
      // Fades with the width's easing, closed it casts no shadow
      className={cn("relative mb-5 mt-3.5 flex shrink-0 overflow-hidden transition-opacity ease-out",
        SIDEBAR_CARD_CLASS, !open && "opacity-0", side === "right" && "justify-end", sheet && "mb-0 mt-0 rounded-b-none border-t border-divider", className)}
    >
      <motion.div style={sheet ? { height: contentExtent, width: "100%" } : { height: "auto", width: contentExtent }} className="flex min-h-0 shrink-0 flex-col">
        {children}
      </motion.div>
      {sheet && (
        <div aria-hidden className="absolute inset-x-0 top-0 z-10 flex h-11 cursor-grab touch-none justify-center pt-1.5 active:cursor-grabbing" onPointerDown={handleGripPointerDown}>
          <div className="h-1 w-9 rounded-full bg-ink-faint/50" />
        </div>
      )}
      {onWidthChange && !sheet && (
        <div
          role="separator"
          aria-orientation="vertical"
          aria-label="Resize sidebar"
          className={cn("absolute inset-y-0 z-10 w-1.5 cursor-col-resize transition-colors hover:bg-hover active:bg-hover", side === "left" ? "right-0" : "left-0")}
          onPointerDown={handleEdgePointerDown}
        />
      )}
    </motion.aside>
  )
}

const THUMB_MIN_PX = 24
/** The thumb stays this long after the last scroll. */
const THUMB_LINGER_MS = 800

const SCROLLER_STYLE: CSSProperties = { scrollbarWidth: "none" }

/** The thin line between a sidebar's sections. */
export const SIDEBAR_LINE_CLASS = "border-t border-divider/50"

/**
 * The vertical scroll area of a sidebar, without the native scrollbar.
 *
 * - Content is cut at its edges: at the top by a thin line, unless `hasTopLine` is false (nothing above it in the card), at the bottom by
 *   the card or the line of the section below
 * - A thin overlay thumb shows while hovered or scrolling and can be dragged, it takes no width from the content
 * - `className` styles the scrolling element (padding, gaps)
 * - `scrollerRef` receives the scrolling element, e.g. to save and restore `scrollTop`
 */
export function SidePanelScroll({ className, hasTopLine = true, scrollerRef: outerScrollerRef, children }: {
  className?: string
  hasTopLine?: boolean
  scrollerRef?: Ref<HTMLDivElement>
  children: ReactNode
}) {
  const scrollerRef = useRef<HTMLDivElement>(null)
  // SAFETY: the scroller div always renders, so it is mounted whenever the handle is read.
  useImperativeHandle(outerScrollerRef, () => scrollerRef.current as HTMLDivElement, [])
  const contentRef = useRef<HTMLDivElement>(null)
  const thumbRef = useRef<HTMLDivElement>(null)
  const [scrolling, setScrolling] = useState(false)
  const lingerTimer = useRef<number | undefined>(undefined)

  // Written to the DOM directly: a scroll event per frame must not re-render the content
  const layout = useCallback(() => {
    const scroller = scrollerRef.current
    const thumb = thumbRef.current
    if (!scroller || !thumb) return
    const { scrollTop, scrollHeight, clientHeight } = scroller
    const overflow = scrollHeight - clientHeight
    thumb.hidden = overflow <= 0
    if (overflow <= 0) return
    const height = Math.max(THUMB_MIN_PX, (clientHeight * clientHeight) / scrollHeight)
    thumb.style.height = `${height}px`
    thumb.style.transform = `translateY(${(scrollTop / overflow) * (clientHeight - height)}px)`
  }, [])

  useLayoutEffect(() => {
    const scroller = scrollerRef.current
    const content = contentRef.current
    if (!scroller || !content) return
    layout()
    if (typeof ResizeObserver === "undefined") return
    const observer = new ResizeObserver(layout)
    observer.observe(scroller)
    observer.observe(content)
    return () => observer.disconnect()
  }, [layout])
  useEffect(() => () => window.clearTimeout(lingerTimer.current), [])

  const onScroll = () => {
    layout()
    setScrolling(true)
    window.clearTimeout(lingerTimer.current)
    lingerTimer.current = window.setTimeout(() => setScrolling(false), THUMB_LINGER_MS)
  }

  const onThumbPointerDown = (event: React.PointerEvent<HTMLDivElement>) => {
    const scroller = scrollerRef.current
    if (event.button !== 0 || !scroller) return
    event.preventDefault()
    const thumb = event.currentTarget
    const startY = event.clientY
    const startTop = scroller.scrollTop
    // One px of thumb travel scrolls this many px of content
    const ratio = (scroller.scrollHeight - scroller.clientHeight) / (scroller.clientHeight - thumb.offsetHeight)
    capturePointerDrag(thumb, event.pointerId, {
      onMove: (moved) => { scroller.scrollTop = startTop + (moved.clientY - startY) * ratio },
    })
  }

  return (
    <div className="group/scroll relative flex min-h-0 flex-1 flex-col">
      {hasTopLine && <div aria-hidden className={cn("mx-2 shrink-0", SIDEBAR_LINE_CLASS)} />}
      <div ref={scrollerRef} onScroll={onScroll} style={SCROLLER_STYLE} className={cn("min-h-0 flex-1 overflow-y-auto", className)}>
        <div ref={contentRef}>{children}</div>
      </div>
      <div
        ref={thumbRef}
        aria-hidden
        onPointerDown={onThumbPointerDown}
        className={cn(
          "absolute right-0.5 top-0 w-1 rounded-full bg-ink-faint/50 transition-[opacity,width] hover:w-1.5 active:w-1.5",
          scrolling ? "opacity-100" : "opacity-0 group-hover/scroll:opacity-100",
        )}
      />
    </div>
  )
}
