// The app's sidebars: a floating card that opens at a window edge or as a bottom sheet, and its scroll area with an overlay thumb.
"use client"

import { useCallback, useEffect, useEffectEvent, useImperativeHandle, useLayoutEffect, useRef, useState, type CSSProperties, type ReactNode, type Ref } from "react"
import { animate, motion, useMotionValue, useReducedMotion, useTransform } from "framer-motion"
import { centerGrowth, isGliding, isResizing, SNAP_IN_PX, SNAP_OUT_PX, stretched } from "@/components/ui/center"
import { capturePointerDrag } from "@/lib/pointer"
import { cn } from "@/lib/utils"

const MIN_WIDTH = 200
const MAX_WIDTH = 600
/** Space between the card and the window edge it is anchored to. */
const GUTTER_PX = 20
/** Distances of an open card to the window's edges: `mt-3.5`, `mb-5` and the gutter. */
export const SIDE_CARD_INSET_PX = { top: 14, bottom: 20, side: GUTTER_PX }
const EASE_S = 0.2

const gutterOf = (cardPx: number) => Math.min(GUTTER_PX, cardPx)
/** Negative for a card wider than `widest`: stretched it lies over the center instead of squeezing it. */
const overlapOf = (cardPx: number, widest: number | undefined) => widest === undefined ? 0 : Math.min(0, widest - cardPx)
/** What a card takes from the center beside it. */
const spaceOf = (cardPx: number, widest: number | undefined) => cardPx + gutterOf(cardPx) + overlapOf(cardPx, widest)

/** A card that crosses the whole center takes longer, or it would jump. */
const SLIDE_OVER_S = 0.34

/** How a card starts the way over the center and back, or goes on with it: `untilMs` is when that way ends. */
function slideOver(isUnderway: boolean, untilMs: number) {
  if (!isUnderway) return { duration: SLIDE_OVER_S, ease: "easeInOut" as const }
  // Its place moved, e.g. with the opening left sidebar: it arrives in time, and from then on goes along at once
  return { duration: Math.max(0, untilMs - performance.now()) / 1000, ease: "easeOut" as const }
}

/** A sheet let go below this share of its height closes. */
const SHEET_KEPT_SHARE = 0.75
/** A downward flick this fast closes a sheet of any height. */
const SHEET_FLICK_PX_PER_MS = 0.5
const SHEET_FLICK_MIN_PX = 16

interface SideCard {
  side: "left" | "right"
  /** Open width in px. */
  width: number
  /** Makes the inner edge a drag handle; runs with the final width. */
  onWidthChange?: (width: number) => void
  /**
   * Widest card beside the center. Pulled further it stretches over the center like a rubber band, then lets go of the pointer
   * and reports a greater width: its owner decides what the snap does. A card wider than this is pulled back the same way.
   */
  maxWidth?: number
  /** Its inner edge meets the other sidebar: a card behind both has the shadow and the look of one. */
  isJoined?: boolean
  /** It lies over the center as a card of its own: it slides there and away slower than a card beside the center. */
  isOverCenter?: boolean
  /** It takes its room from the center: a view over the center then gets the width that is left once this card has eased. */
  movesCenter?: boolean
}

/** As wide as its parent. Its top 44 px pull it down: what is to be pressed there needs `relative z-20`. */
interface BottomSheet {
  side: "bottom"
  /** Open height in px. */
  height: number
  /** Runs when the sheet was pulled down. */
  onDismiss: () => void
}

type PanelPlacement = SideCard | BottomSheet

type SidePanelProps = PanelPlacement & {
  open: boolean
  /** Runs once the closing animation ended, when the content can no longer be seen. */
  onShut?: () => void
  /** Runs once the card arrived at its open place, also after a change of its width. */
  onArrived?: () => void
  /** Accessible name of the panel landmark. */
  label?: string
  className?: string
  children: ReactNode
  ref?: Ref<HTMLElement>
}

/** Look of a sidebar card, for every floating card that should read as one. */
export const SIDEBAR_CARD_CLASS = "rounded-2xl bg-surface shadow-[var(--shadow-panel)]"
const JOINED_CLASS = { left: "rounded-r-none shadow-none", right: "rounded-l-none shadow-none" }

/** The easing extents of the card and its content, widths of a side card and heights of a sheet, with the drag handlers that change them. */
function usePanelExtent(placement: PanelPlacement, open: boolean, onShut: (() => void) | undefined, onArrived: (() => void) | undefined) {
  const isSheet = placement.side === "bottom"
  const extent = isSheet ? placement.height : placement.width
  const isOverCenter = !isSheet && placement.isOverCenter === true
  const movesCenter = !isSheet && placement.movesCenter === true
  const cardExtent = useMotionValue(open ? extent : 0)
  const contentExtent = useMotionValue(extent)
  const shown = useRef({ open, extent, isSheet, isOverCenter })
  const slideEndMs = useRef(0)
  /** Ends the running drag's listeners and body styles, null while not dragging. */
  const stopDrag = useRef<(() => void) | null>(null)
  /** Eases the card back when a drag ended where its owner does not let it stay. */
  const [dragCount, setDragCount] = useState(0)
  const reduceMotion = useReducedMotion()
  const isShutDue = useRef(false)
  const settled = useEffectEvent(() => {
    if (open) onArrived?.()
    if (!isShutDue.current) return
    isShutDue.current = false
    onShut?.()
  })
  const announceCenterGrowth = useEffectEvent((target: number) => {
    if (isSheet || !placement.movesCenter) return
    const { maxWidth } = placement
    // A dragged edge heads for no place
    centerGrowth.set(() => isResizing.get() ? 0 : spaceOf(cardExtent.get(), maxWidth) - spaceOf(target, maxWidth))
  })

  useEffect(() => {
    const previous = shown.current
    if (stopDrag.current) {
      if (previous.open === open) return
      stopDrag.current()
      stopDrag.current = null
    }
    shown.current = { open, extent, isSheet, isOverCenter }
    if (previous.open !== open) isShutDue.current = !open
    // A sheet follows its box, and a switch between card and sheet, at once
    const isSheetInvolved = isSheet || previous.isSheet
    // Easing after the edge another sidebar is dragged by, this one would trail behind the hand
    const isInstant = reduceMotion || isGliding.get() || isResizing.get() || (isSheetInvolved && previous.open === open)
    const isSliding = isOverCenter || previous.isOverCenter
    // Until its place is measured the extent is not positive, and nothing has moved yet
    const isMeasured = previous.extent > 0
    const isUnderway = isMeasured && isOverCenter && previous.isOverCenter && previous.open === open && previous.extent !== extent
    if (isSliding && !isUnderway) slideEndMs.current = performance.now() + SLIDE_OVER_S * 1000
    const easing = isSliding ? slideOver(isUnderway, slideEndMs.current) : { duration: EASE_S, ease: "easeOut" as const }
    // The content keeps its open extent while the card eases, so it slides instead of reflowing
    if (open) contentExtent.set(extent)
    const target = open ? extent : 0
    announceCenterGrowth(target)
    const controls = animate(cardExtent, target, { ...easing, ...(isInstant && { duration: 0 }), onComplete: () => settled() })
    return controls.stop
  }, [open, extent, isSheet, isOverCenter, cardExtent, contentExtent, reduceMotion, dragCount])
  // A drag cut short by unmounting (e.g. closing the tab) must not leave the app unselectable
  useEffect(() => () => stopDrag.current?.(), [])
  // Gone or laid over the center, the card no longer takes room from it
  useEffect(() => movesCenter ? () => centerGrowth.set(() => 0) : undefined, [movesCenter])

  // Pointer capture keeps the drag on the handle while the pointer crosses an iframe (previews)
  const handleEdgePointerDown = (event: React.PointerEvent<HTMLDivElement>) => {
    if (event.button !== 0 || placement.side === "bottom" || !placement.onWidthChange) return
    event.preventDefault()
    const { side, onWidthChange, maxWidth } = placement
    const startX = event.clientX
    const startWidth = cardExtent.get()
    // The inner edge moves: rightward widens a left card, leftward a right one
    const direction = side === "left" ? 1 : -1
    const widest = maxWidth ?? MAX_WIDTH
    const isSnapping = maxWidth !== undefined
    const isPulledBack = isSnapping && startWidth > widest
    const clamp = (px: number) => Math.min(widest, Math.max(MIN_WIDTH, px))
    const finish = (width: number) => {
      stopDrag.current = null
      isResizing.set(false)
      onWidthChange(width)
      setDragCount((count) => count + 1)
    }
    isResizing.set(true)
    const release = capturePointerDrag(event.currentTarget, event.pointerId, {
      pageCursor: "col-resize",
      onMove: (moved) => {
        const pointerWidth = startWidth + direction * (moved.clientX - startX)
        const pulled = isPulledBack ? startWidth - pointerWidth : isSnapping ? pointerWidth - widest : 0
        const next = isPulledBack ? startWidth - stretched(pulled) : clamp(pointerWidth) + stretched(pulled)
        cardExtent.set(next)
        contentExtent.set(next)
        if (pulled < (isPulledBack ? SNAP_OUT_PX : SNAP_IN_PX)) return
        release()
        finish(isPulledBack ? widest : widest + 1)
      },
      onEnd: () => finish(isPulledBack ? startWidth : clamp(cardExtent.get())),
    })
    stopDrag.current = () => {
      release()
      isResizing.set(false)
    }
  }

  const handleGripPointerDown = (event: React.PointerEvent<HTMLDivElement>) => {
    if (event.button !== 0 || placement.side !== "bottom") return
    event.preventDefault()
    const { height, onDismiss } = placement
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
 * A sidebar card at the `side` edge of the window, or a sheet at the bottom of its column. Scrolling content goes in a `SidePanelScroll`.
 *
 * The content stays mounted while the panel is closed, then inert, and when `side` changes.
 */
export function SidePanel({ open, onShut, onArrived, label, className, children, ref, ...placement }: SidePanelProps) {
  const { side } = placement
  const isSheet = side === "bottom"
  const isResizable = !isSheet && placement.onWidthChange !== undefined
  const joinedSide = placement.side !== "bottom" && placement.isJoined ? placement.side : null
  const { cardExtent, contentExtent, handleEdgePointerDown, handleGripPointerDown } = usePanelExtent(placement, open, onShut, onArrived)
  const gutter = useTransform(cardExtent, gutterOf)
  const widest = side === "bottom" ? undefined : placement.maxWidth
  const overlap = useTransform(cardExtent, (px) => overlapOf(px, widest))
  const gutters = side === "left" ? { marginLeft: gutter, marginRight: overlap } : { marginLeft: side === "right" ? overlap : 0, marginRight: side === "right" ? gutter : 0 }
  return (
    <motion.aside
      ref={ref}
      aria-label={label}
      data-find-area
      data-joined={joinedSide !== null || undefined}
      aria-hidden={!open}
      inert={!open}
      // Both layouts name every property: motion leaves one that goes missing at its last value
      style={isSheet ? { ...gutters, height: cardExtent, width: "100%" } : { ...gutters, height: "auto", width: cardExtent }}
      // Closed it casts no shadow
      className={cn("relative mb-5 mt-3.5 flex shrink-0 overflow-hidden transition-opacity ease-out",
        SIDEBAR_CARD_CLASS, joinedSide && JOINED_CLASS[joinedSide], !open && "opacity-0", side === "right" && "justify-end", isSheet && "mb-0 mt-0 rounded-b-none border-t border-divider", className)}
    >
      <motion.div style={isSheet ? { height: contentExtent, width: "100%" } : { height: "auto", width: contentExtent }} className="flex min-h-0 shrink-0 flex-col">
        {children}
      </motion.div>
      {isSheet && (
        <div aria-hidden className="absolute inset-x-0 top-0 z-10 flex h-11 cursor-grab touch-none justify-center pt-1.5 active:cursor-grabbing" onPointerDown={handleGripPointerDown}>
          <div className="h-1 w-9 rounded-full bg-ink-faint/50" />
        </div>
      )}
      {/* Below the heads, which read as one bar */}
      {joinedSide === "right" && <div aria-hidden className="absolute bottom-0 left-0 top-10 z-10 w-px bg-divider" />}
      {isResizable && (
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
const THUMB_LINGER_MS = 800

const SCROLLER_STYLE: CSSProperties = { scrollbarWidth: "none" }

export const SIDEBAR_LINE_CLASS = "border-t border-divider/50"

/** The vertical scroll area of a sidebar; its thumb shows while hovered or scrolling and takes no width. `className` styles the scrolling element. */
export function SidePanelScroll({ className, hasTopLine = true, scrollerRef: outerScrollerRef, children }: {
  className?: string
  /** Off where nothing lies above the content in the card. */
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
      {hasTopLine && <div aria-hidden className={cn("mx-2 shrink-0 in-data-joined:mx-0", SIDEBAR_LINE_CLASS)} />}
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
