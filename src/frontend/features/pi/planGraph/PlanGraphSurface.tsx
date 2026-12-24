// The plan graph's drawing surface: plans from left to right, each opening in place into its waves and tasks, on a read-only React Flow.
// - planGraphModel decides what is visible, planGraphLayout where it lies, components/diagram routes the connections; this joins them
// - Every size is a constant, so nodes carry their measurements from the start: the first frame is final,
//   and there is no copy of the nodes to keep in step with `work`
// - The camera moves only by the user's hand: once framed, new data, a hidden panel and a resized box leave it alone, so no card
//   moves away from the pointer when the details strip takes a part of the box. A selected card is brought into view.
//   Opening a card shifts it in the same frame by as much as the layout moved that card
// - React Flow mounts once the box has a size and there is a card to frame; mounted earlier, inside a hidden panel, it would frame nothing
"use client"

import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type KeyboardEvent, type ReactElement, type RefObject } from "react"
import { ReactFlow, type ReactFlowInstance, type Viewport } from "@xyflow/react"
import "@xyflow/react/dist/style.css"
import { Maximize } from "lucide-react"
import { nestCards } from "@/components/diagram/nestedNodes"
import { useFrameRoutes } from "@/components/diagram/useConnectionRoutes"
import { MAX_ZOOM, MIN_ZOOM } from "@/components/diagram/useSurfaceCamera"
import { IconButton } from "@/components/ui/IconButton"
import { useElementSize } from "@/hooks/useElementSize"
import type { Point } from "@/lib/domain/edgeRouting"
import type { ViewportSize } from "@/lib/domain/viewport"
import type { WorkGraph } from "agent-factory/answers"
import { CardActionsContext, CardFactsContext, PlanGraphCard, type CardActions, type PlanGraphCardNode } from "./PlanGraphCard"
import { PlanGraphConnection, type PlanGraphConnectionEdge } from "./PlanGraphConnection"
import { CARD_SIZE, FRAME_PADDING, layoutPlanGraph, type PlacedCard } from "./planGraphLayout"
import { chainOf, planCounts, visibleGraph, type GraphChain, type NodeFacts, type PlanCount, type VisibleGraph } from "./planGraphModel"
import { StateDot } from "./StateDot"

interface PlanGraphSurfaceProps {
  work: WorkGraph
  shownPlanIds: ReadonlySet<string>
  /** Must stay the same object while its content does, as `shownPlanIds`. */
  factsById: ReadonlyMap<string, NodeFacts>
  nowMs: number
  /** An id without a card on the surface lights and dims nothing. */
  selectedId: string | null
  onSelect: (id: string | null) => void
}

type SurfaceFlow = ReactFlowInstance<PlanGraphCardNode, PlanGraphConnectionEdge>

// Module-level so React Flow does not remount every card on each render.
const nodeTypes = { "plan-graph-card": PlanGraphCard }
const edgeTypes = { "plan-graph-connection": PlanGraphConnection }

/** Screen pixels kept free between the box's edge and what is framed or brought into view. */
const VIEW_MARGIN_PX = 16
/** The first view goes no smaller, so its cards can be read; what does not fit is a pan away. */
const MIN_READABLE_ZOOM = 0.8
const CAMERA_GLIDE_MS = 180

/** The plans of `shownPlanIds` as a graph; fills its parent's box. */
export function PlanGraphSurface({ work, shownPlanIds, factsById, nowMs, selectedId, onSelect }: PlanGraphSurfaceProps): ReactElement {
  const [openIds, setOpenIds] = useState<ReadonlySet<string>>(new Set())
  const [areEndedShown, setAreEndedShown] = useState(false)
  const graph = useMemo(() => visibleGraph(work, { shownPlanIds, openIds, areEndedShown, factsById }), [work, shownPlanIds, openIds, areEndedShown, factsById])
  const placedCards = useMemo(() => layoutPlanGraph(graph.cards, graph.connections), [graph])
  const routes = useFrameRoutes(placedCards, graph.connections, FRAME_PADDING)
  const chain = useMemo(() => selectedId === null ? null : chainOf(graph, selectedId), [graph, selectedId])
  const nodes = useMemo(() => flowNodes(graph, placedCards, chain, selectedId), [graph, placedCards, chain, selectedId])
  const edges = useMemo(() => flowEdges(graph, routes, chain), [graph, routes, chain])

  const boxRef = useRef<HTMLDivElement>(null)
  const { firstViewport, setFlow, holdCard, reveal, fitAll } = useGraphCamera(boxRef, placedCards)
  // Selecting opens the details strip, which can take the spot the card was pressed at
  useEffect(() => {
    if (selectedId !== null) reveal(selectedId)
  }, [selectedId, reveal])

  const cardActions = useMemo<CardActions>(() => ({
    onSelect,
    onToggle: (id) => {
      holdCard(id)
      setOpenIds((current) => toggled(current, id))
    },
    onReach: reveal,
  }), [onSelect, holdCard, reveal])

  const cardFacts = useMemo(() => ({ factsById, nodeById: new Map(work.nodes.map((node) => [node.id, node])), nowMs }), [factsById, work, nowMs])
  const counts = useMemo(() => planCounts(work, shownPlanIds), [work, shownPlanIds])
  const agentCount = [...shownPlanIds].reduce((count, id) => count + (factsById.get(id)?.agentCount ?? 0), 0)

  const toggleEnded = () => {
    holdCard(selectedId)
    setAreEndedShown((current) => !current)
  }
  const handleKeyDown = (event: KeyboardEvent) => {
    if (event.key !== "Escape" || selectedId === null) return
    event.preventDefault()
    event.stopPropagation()
    onSelect(null)
  }

  return (
    // Focusable, so Escape arrives here too after a press on the empty surface or in a browser that does not focus pressed buttons
    <div role="group" aria-label="Plan graph" tabIndex={-1} onKeyDown={handleKeyDown} className="flex h-full min-h-0 w-full min-w-0 flex-col outline-none">
      <div className="flex min-h-8 shrink-0 flex-wrap items-center gap-x-1 px-1 text-xs">
        {counts.map((count) => <CountButton key={count.tone} count={count} selectedId={selectedId} onSelect={onSelect} />)}
        {agentCount > 0 && <span className="px-2 tabular-nums text-ink-subtle">{agentCount} {agentCount === 1 ? "agent" : "agents"}</span>}
        {graph.endedPlanCount > 0 && (
          <button type="button" onClick={toggleEnded}
            className="h-7 min-w-0 truncate rounded-md px-2 text-ink-subtle transition-colors hover:bg-hover hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted">
            {`${areEndedShown ? "Hide" : "Show"} ${graph.endedPlanCount} ended ${graph.endedPlanCount === 1 ? "plan" : "plans"}`}
          </button>
        )}
        <div className="ml-auto"><IconButton icon={Maximize} label="Fit view" onClick={fitAll} /></div>
      </div>
      <div ref={boxRef} className="relative min-h-0 flex-1">
        {firstViewport && (
          <CardActionsContext.Provider value={cardActions}><CardFactsContext.Provider value={cardFacts}>
            <ReactFlow<PlanGraphCardNode, PlanGraphConnectionEdge>
              nodes={nodes} edges={edges} nodeTypes={nodeTypes} edgeTypes={edgeTypes}
              onInit={setFlow} defaultViewport={firstViewport} minZoom={MIN_ZOOM} maxZoom={MAX_ZOOM}
              onPaneClick={() => onSelect(null)}
              // The cards' own buttons take presses and keys; React Flow only pans and zooms
              nodesDraggable={false} nodesConnectable={false} nodesFocusable={false} edgesFocusable={false} elementsSelectable={false}
              disableKeyboardA11y deleteKeyCode={null} zoomOnDoubleClick={false} proOptions={{ hideAttribution: true }}
            />
          </CardFactsContext.Provider></CardActionsContext.Provider>
        )}
      </div>
    </div>
  )
}

/** How many plans are in one state; pressing it walks through them. */
function CountButton({ count: { tone, label, planIds }, selectedId, onSelect }: {
  count: PlanCount; selectedId: string | null; onSelect: (id: string) => void
}) {
  // -1 for a selection elsewhere, so the walk starts at the first plan
  const nextId = planIds[(planIds.indexOf(selectedId ?? "") + 1) % planIds.length]
  return (
    <button type="button" onClick={() => onSelect(nextId)}
      className="flex h-7 items-center gap-1.5 rounded-md px-2 text-ink-muted transition-colors hover:bg-hover hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted">
      <StateDot tone={tone} />
      <span className="tabular-nums">{planIds.length} {label}</span>
    </button>
  )
}

/** Frames the graph once, then moves only to hold a card in place, to reveal a focused or selected one, or on request. */
function useGraphCamera(boxRef: RefObject<HTMLDivElement | null>, placedCards: PlacedCard[]) {
  const [flow, setFlow] = useState<SurfaceFlow | null>(null)
  const boxSize = useElementSize(boxRef)
  const [firstViewport, setFirstViewport] = useState<Viewport | null>(null)
  const canFrame = boxSize.width > 0 && boxSize.height > 0 && placedCards.length > 0
  if (firstViewport === null && canFrame) setFirstViewport(readableViewport(placedCards, boxSize))

  const placedCardsRef = useRef(placedCards)
  /** Set while a change of what is open is under way: the card to keep at its spot, null when there is none. */
  const heldCardRef = useRef<{ card: PlacedCard | null } | null>(null)
  const holdCard = useCallback((id: string | null) => {
    heldCardRef.current = { card: placedCardsRef.current.find((card) => card.id === id) ?? null }
  }, [])
  useLayoutEffect(() => {
    placedCardsRef.current = placedCards
    // Nothing to frame: a hold stays pending, so the next cards to arrive are framed
    if (placedCards.length === 0) return
    const held = heldCardRef.current
    heldCardRef.current = null
    const box = boxRef.current
    if (!held || !flow || !box) return
    const heldCard = held.card
    const cardNow = heldCard && placedCards.find((card) => card.id === heldCard.id)
    void flow.setViewport(cardNow
      ? shiftedViewport(flow.getViewport(), heldCard.position, cardNow.position)
      : readableViewport(placedCards, { width: box.clientWidth, height: box.clientHeight }))
  }, [placedCards, flow, boxRef])

  const reveal = useCallback((id: string) => {
    const card = placedCardsRef.current.find((placed) => placed.id === id)
    const box = boxRef.current
    if (!card || !flow || !box) return
    const viewport = flow.getViewport()
    const x = revealedOffset(viewport.x, card.position.x * viewport.zoom, CARD_SIZE.width * viewport.zoom, box.clientWidth)
    const y = revealedOffset(viewport.y, card.position.y * viewport.zoom, CARD_SIZE.height * viewport.zoom, box.clientHeight)
    if (x !== viewport.x || y !== viewport.y) void flow.setViewport({ x, y, zoom: viewport.zoom }, { duration: glideMs() })
  }, [flow, boxRef])
  const fitAll = useCallback(() => {
    void flow?.fitView({ padding: `${VIEW_MARGIN_PX}px`, maxZoom: 1, duration: glideMs() })
  }, [flow])

  return { firstViewport, setFlow, holdCard, reveal, fitAll }
}

const glideMs = () => window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ? 0 : CAMERA_GLIDE_MS

/** The whole graph from the top, or its beginning at a readable size when it does not fit; needs at least one card. */
function readableViewport(cards: readonly PlacedCard[], box: ViewportSize): Viewport {
  const width = Math.max(...cards.map((card) => card.position.x + card.width))
  const height = Math.max(...cards.map((card) => card.position.y + card.height))
  const fittingZoom = Math.min((box.width - 2 * VIEW_MARGIN_PX) / width, (box.height - 2 * VIEW_MARGIN_PX) / height, 1)
  const zoom = Math.max(fittingZoom, MIN_READABLE_ZOOM)
  const centredX = (box.width - width * zoom) / 2
  return { x: Math.max(VIEW_MARGIN_PX, centredX), y: VIEW_MARGIN_PX, zoom }
}

/** The viewport that shows what lay at `before` at the same spot now that it lies at `after`. */
const shiftedViewport = ({ x, y, zoom }: Viewport, before: Point, after: Point): Viewport =>
  ({ x: x + (before.x - after.x) * zoom, y: y + (before.y - after.y) * zoom, zoom })

/** The nearest offset along one axis that shows a stretch of the graph; one longer than the box is shown from its start. */
function revealedOffset(offset: number, start: number, length: number, boxLength: number): number {
  const lowest = VIEW_MARGIN_PX - start
  const highest = boxLength - VIEW_MARGIN_PX - start - length
  return Math.max(lowest, Math.min(highest, offset))
}

function toggled(ids: ReadonlySet<string>, id: string): ReadonlySet<string> {
  const next = new Set(ids)
  if (!next.delete(id)) next.add(id)
  return next
}

/** Nodes in the order of the cards, a card's contents right after it: this is also the order the Tab key walks. */
function flowNodes(graph: VisibleGraph, placedCards: PlacedCard[], chain: GraphChain | null, selectedId: string | null): PlanGraphCardNode[] {
  const cardById = new Map(graph.cards.map((card) => [card.id, card]))
  const isDimming = chain !== null && chain.cardIds.size > 0
  const nodes = nestCards(placedCards, ({ id, width, height }) => ({
    type: "plan-graph-card" as const,
    data: { card: cardById.get(id)!, isSelected: id === selectedId, isDimmed: isDimming && !chain.cardIds.has(id) },
    measured: { width, height },
  }))
  const nodeById = new Map(nodes.map((node) => [node.id, node]))
  return placedCards.map((card) => nodeById.get(card.id)!)
}

function flowEdges(graph: VisibleGraph, routes: ReadonlyMap<string, Point[]>, chain: GraphChain | null): PlanGraphConnectionEdge[] {
  const titleById = new Map(graph.cards.map((card) => [card.id, card.node.title]))
  const isDimming = chain !== null && chain.cardIds.size > 0
  return graph.connections.flatMap(({ id, source, target, fulfilled, isMoving }) => {
    const route = routes.get(id)
    if (!route) return []
    const emphasis = !isDimming ? "none" as const : chain.connectionIds.has(id) ? "lit" as const : "dimmed" as const
    return [{
      id, source, target, type: "plan-graph-connection" as const,
      ariaLabel: `${titleById.get(target)} waits for ${titleById.get(source)}`,
      data: { route, isFulfilled: fulfilled, isMoving, emphasis },
    }]
  })
}
