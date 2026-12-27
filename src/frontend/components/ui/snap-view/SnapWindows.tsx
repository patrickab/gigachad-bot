// The floating views over the whole app; they do not block what lies behind them.
// - One rounded card without a shadow: a thin bar with the name, a straight line, the content; dragged by that bar only
// - Dropped with its top edge on the top bar a view becomes a tab, with its right edge at the window's a tab of the side panel, with its left edge there it fills the sidebar; each also has a button
// - While it is dragged, the shape of where it would land shows over a target, and near one the frame stretches towards it. The content is stretched as a picture and laid out once, for where it lands
// - Let go over a target, a frame with the content springs from the window to its new place
// - A view pulled out of a dock or tab opens as a window in the middle of its drag (`freeDrag`), which the window carries on
"use client"

import { useCallback, useEffect, useEffectEvent, useLayoutEffect, useRef, useState, type PointerEvent as ReactPointerEvent } from "react"
import { animate, motion, useMotionValue, useReducedMotion, type MotionStyle } from "framer-motion"
import { Maximize2, PanelLeft, PanelRight } from "lucide-react"
import { FloatingPanel } from "@/components/ui/FloatingWindow"
import { useStore } from "@/hooks/useStore"
import { capturePointerDrag } from "@/lib/pointer"
import { cn } from "@/lib/utils"
import { snapViewKind, type SnapViewKind, viewTabItem } from "./defineSnapView"
import { freeDrag } from "./detachDrag"
import { BAR_PX, FRAME_RESIZE_TICKS, VIEW_CARD_CLASS } from "./frame"
import { DROP_TARGETS, LANDING, landingPlaces, magnetAt, PULL_SPRING, type DropTarget } from "./magnet"
import { dockView, MIN_VIEW_SIZE, openViews, placeView, type OpenView, type SnapRect } from "./openViews"
import { BarButton, SnapBar } from "./SnapBar"
import { SnapSlot } from "./SnapContent"

/** A press that moves less is a click on the bar. */
const DRAG_START_PX = 4
/** So much of a window always stays in view, to grab it again. */
const KEPT_IN_VIEW_PX = 120

/** The faint shape of where a view would land. */
const LANDING_CLASS = "absolute rounded-2xl border border-ink/10 bg-ink/5"

const movedBy = (start: SnapRect, dx: number, dy: number): SnapRect => ({ ...start, x: start.x + dx, y: start.y + dy })
const boxOf = ({ x, y, width, height }: SnapRect) => ({ left: x, top: y, width, height })

function SnapWindow({ view, kind, level, onLand, onDragOver }: {
  view: OpenView
  kind: SnapViewKind
  level: number
  onLand: (target: DropTarget, from: SnapRect) => void
  /** The target the dragged window touches; undefined once no window is dragged. */
  onDragOver: (target: DropTarget | null | undefined) => void
}) {
  const title = kind.useTitle(view)
  const reduceMotion = useReducedMotion()
  const panelRef = useRef<HTMLDivElement>(null)
  // Local while dragging, stored once at the end
  const [draft, setDraft] = useState<SnapRect | null>(null)
  /** The size the content keeps while its window is moved. */
  const [heldSize, setHeldSize] = useState<{ width: number; height: number } | null>(null)
  const [side, setSide] = useState<DropTarget>("panel")
  const pull = useMotionValue(0)
  const stopDrag = useRef<(() => void) | null>(null)
  useEffect(() => () => {
    if (!stopDrag.current) return
    stopDrag.current()
    onDragOver(undefined)
  }, [onDragOver])
  const rect = draft ?? view.rect

  const canFillTab = viewTabItem(kind, view) !== null
  const currentRect = (): SnapRect => {
    // From where the window is shown: a small browser window holds it back from its stored place
    const box = panelRef.current?.getBoundingClientRect()
    return box ? { x: box.left, y: box.top, width: box.width, height: box.height } : view.rect
  }

  /** Follow the pointer, which was at `from` with the window at `start`, with the rect `rectAt` gives for its travel; one that `snaps` is taken by the edges, one that `isMoving` is no click any more. */
  const follow = ({ handle, pointerId, from, start, cursor, rectAt, snaps, isMoving = false }: {
    handle: HTMLElement
    pointerId: number
    from: { x: number; y: number }
    start: SnapRect
    cursor: string
    rectAt: (start: SnapRect, dx: number, dy: number) => SnapRect
    snaps: boolean
    isMoving?: boolean
  }) => {
    let last: SnapRect | null = isMoving ? start : null
    let target: DropTarget | null = null
    let goal = 0
    const pullTo = (next: number) => {
      if (next === goal) return
      goal = next
      if (!reduceMotion) animate(pull, next, PULL_SPRING)
    }
    // A drag whose release never arrived ends here
    stopDrag.current?.()
    stopDrag.current = capturePointerDrag(handle, pointerId, {
      pageCursor: cursor,
      onMove: (move) => {
        const dx = move.clientX - from.x
        const dy = move.clientY - from.y
        if (!last && Math.hypot(dx, dy) < DRAG_START_PX) return
        if (!last && snaps) setHeldSize({ width: start.width, height: start.height })
        last = rectAt(start, dx, dy)
        setDraft(last)
        if (!snaps) return
        const magnet = magnetAt(last, dx, dy, canFillTab)
        target = magnet.target
        if (magnet.pull > 0) setSide(magnet.side)
        pullTo(magnet.pull)
        onDragOver(target)
      },
      onEnd: () => {
        stopDrag.current = null
        const shown = currentRect()
        setDraft(null)
        setHeldSize(null)
        pullTo(0)
        if (snaps) onDragOver(undefined)
        if (target) onLand(target, shown)
        else if (last) placeView(view.id, last)
      },
    })
  }

  const drag = (event: ReactPointerEvent<HTMLElement>, cursor: string, rectAt: (start: SnapRect, dx: number, dy: number) => SnapRect, snaps: boolean) => {
    if (event.button !== 0) return
    event.preventDefault()
    follow({ handle: event.currentTarget, pointerId: event.pointerId, from: { x: event.clientX, y: event.clientY }, start: currentRect(), cursor, rectAt, snaps })
  }

  const held = useStore(freeDrag, (free) => free?.id === view.id ? free : null)
  const [isOpenedByDrag] = useState(() => freeDrag.get() !== null)
  const carryOn = useEffectEvent(({ pointerId, from, rect: start, stop }: NonNullable<typeof held>) => {
    stop()
    follow({ handle: document.documentElement, pointerId, from, start, cursor: "grabbing", rectAt: movedBy, snaps: true, isMoving: true })
  })
  // Before the paint, and again when strict mode ended the drag with its first unmount
  useLayoutEffect(() => { if (held) carryOn(held) }, [held])

  const contentSize = heldSize ?? held?.rect
  const isPulledUp = side === "tab"
  const stretch = (px: number) => `calc(var(--pull) * ${px}px)`
  return (
    <FloatingPanel
      ref={panelRef}
      role="dialog"
      isInstant={isOpenedByDrag}
      aria-label={`${kind.noun} ${title}`}
      className={cn("pointer-events-auto absolute max-h-[calc(100vh-1rem)] max-w-[calc(100vw-1rem)] shadow-none", VIEW_CARD_CLASS)}
      style={{
        "--pull": pull,
        left: `calc(clamp(${KEPT_IN_VIEW_PX - rect.width}px, ${rect.x}px, calc(100vw - ${KEPT_IN_VIEW_PX}px)) - ${stretch(isPulledUp ? 14 : 0)})`,
        top: `calc(clamp(0px, ${rect.y}px, calc(100vh - 48px)) - ${stretch(isPulledUp ? 0 : 12)})`,
        width: `calc(${rect.width}px + ${stretch(isPulledUp ? 28 : 0)})`,
        height: `calc(${rect.height}px + ${stretch(isPulledUp ? 0 : 24)})`,
        zIndex: level,
      } as MotionStyle}
    >
      <div data-find-area className="group/window relative flex min-h-0 flex-1 flex-col" onPointerDownCapture={() => placeView(view.id)}>
        <SnapBar view={view} kind={kind} onPress={(event) => drag(event, "grabbing", movedBy, true)}>
          {canFillTab && <BarButton icon={Maximize2} label="Open as tab" onClick={() => onLand("tab", currentRect())} />}
          <BarButton icon={PanelLeft} label="Move to sidebar" onClick={() => onLand("sidebar", currentRect())} />
          <BarButton icon={PanelRight} label="Move to side panel" onClick={() => onLand("panel", currentRect())} />
        </SnapBar>
        <div className="relative flex min-h-0 flex-1 items-center justify-center">
          <div className="relative size-full shrink-0" style={contentSize ? {
            width: contentSize.width - 2, height: contentSize.height - BAR_PX - 2,
            transform: isPulledUp ? `scaleX(calc(1 + var(--pull) * ${28 / contentSize.width}))` : `scaleY(calc(1 + var(--pull) * ${24 / (contentSize.height - BAR_PX)}))`,
          } : undefined}>
            <SnapSlot id={view.id} className="absolute inset-0" />
          </div>
        </div>
        <div
          className="absolute bottom-0 right-0 z-50 size-5 cursor-nwse-resize touch-none"
          data-snap-resize
          onPointerDown={(event) => drag(event, "nwse-resize", (start, dx, dy) => ({
            ...start, width: Math.max(MIN_VIEW_SIZE.width, start.width + dx), height: Math.max(MIN_VIEW_SIZE.height, start.height + dy),
          }), false)}
        >
          <svg aria-hidden viewBox="0 0 16 16" className="size-4 text-ink-faint opacity-50 transition-opacity group-hover/window:opacity-90">
            <path d={FRAME_RESIZE_TICKS} stroke="currentColor" strokeWidth={1.25} strokeLinecap="round" fill="none" />
          </svg>
        </div>
      </div>
    </FloatingPanel>
  )
}

interface Flight { id: string; from: SnapRect; to: SnapRect; hasContent: boolean }

/** The way of a view from its window to `to`, with its content already laid out for the new place and revealed by the growing frame. */
function FlyingView({ flight, onLanded }: { flight: Flight; onLanded: () => void }) {
  const { id, from, to, hasContent } = flight
  return (
    <motion.div
      data-snap-flight
      className={cn("absolute", VIEW_CARD_CLASS)}
      style={{ zIndex: 1000 }}
      initial={{ ...boxOf(from), opacity: 1 }}
      animate={{ ...boxOf(to), opacity: hasContent ? 1 : 0 }}
      transition={LANDING}
      onAnimationComplete={onLanded}
    >
      <div className="absolute inset-x-0 top-0 border-b border-divider bg-surface" style={{ height: BAR_PX }} />
      {hasContent && (
        <div className="absolute left-0" style={{ top: BAR_PX, width: to.width - 2, height: to.height - BAR_PX - 2 }}>
          <SnapSlot id={id} isFront className="absolute inset-0" />
        </div>
      )}
    </motion.div>
  )
}

/** Every floating view. `activeTabId` is the tab whose side panel takes a dropped one, `onDockInSidebar` also opens the sidebar, `onDocked` hears of both. */
export function SnapWindows({ activeTabId, onOpenAsTab, onDockInSidebar, onDocked }: { activeTabId: string | null; onOpenAsTab: (view: OpenView) => void; onDockInSidebar: (view: OpenView) => void; onDocked?: (view: OpenView) => void }) {
  const views = useStore(openViews)
  const reduceMotion = useReducedMotion()
  const [landing, setLanding] = useState<{ over: DropTarget | null; places: Record<DropTarget, SnapRect> } | null>(null)
  const [flight, setFlight] = useState<Flight | null>(null)
  // Measured once per drag
  const showLanding = useCallback((over: DropTarget | null | undefined) => {
    setLanding((shown) => over === undefined ? null : shown?.over === over ? shown : { over, places: shown?.places ?? landingPlaces() })
  }, [])
  /** Where a view that popped free would be while its window is not open yet. */
  const outline = useStore(freeDrag, (free) => free && free.id === null ? free.rect : null)
  // Drawn in a fixed order, stacked by level: moving a window's element would end its drag and its focus
  const floating = views.map((view, level) => ({ view, level, kind: snapViewKind(view.kind) })).filter(({ view }) => view.dockedIn === null)
    .sort((first, second) => first.view.id < second.view.id ? -1 : 1)
  if (floating.length === 0 && !outline && !flight) return null
  const land = (view: OpenView, target: DropTarget, from: SnapRect) => {
    if (target === "panel" && !activeTabId) return
    if (!reduceMotion) setFlight({ id: view.id, from, to: landingPlaces()[target], hasContent: target !== "tab" })
    if (target === "tab") onOpenAsTab(view)
    else if (target === "sidebar") onDockInSidebar(view)
    else if (activeTabId) dockView(view.id, activeTabId)
    if (target !== "tab") onDocked?.(view)
  }
  return (
    <div className="pointer-events-none fixed inset-0 isolate z-[80] overflow-hidden">
      {/* Before the windows and on the level of the top one: under the dragged window, over the others */}
      {landing && (
        <div className="absolute inset-0" style={{ zIndex: views.length - 1 }} data-snap-drop={landing.over ?? "none"}>
          {DROP_TARGETS.map((target) => (
            <div key={target} className={cn(LANDING_CLASS, "transition-opacity duration-75 motion-reduce:transition-none", landing.over === target ? "opacity-100" : "opacity-0")} style={boxOf(landing.places[target])} />
          ))}
        </div>
      )}
      {outline && (
        <div data-snap-outline className={LANDING_CLASS} style={{ ...boxOf(outline), zIndex: views.length }} />
      )}
      {floating.map(({ view, level, kind }) => kind && (
        <SnapWindow key={view.id} view={view} kind={kind} level={level} onLand={(target, from) => land(view, target, from)} onDragOver={showLanding} />
      ))}
      {flight && <FlyingView key={flight.id} flight={flight} onLanded={() => setFlight(null)} />}
    </div>
  )
}
