// The plan graph on the shared diagram surface: plans from left to right, each opening in place into its waves and tasks, to look at and not to edit.
// - planGraphModel decides what is visible, planGraphLayout where it lies, components/diagram draws the surface, the frames and the lines
//   and routes the connections; this joins them and holds what is open and the ended switch
// - Every size is a constant, so nodes carry their measurements from the start: the first frame is final,
//   and there is no copy of the nodes to keep in step with `work`
// - Routes arriving, a new answer and the clock each rebuild every node and edge. `useUnchangedItems` keeps those with the same content
//   the same objects, and cards and lines compare only their `data`: so only what changed renders again, with 1000 cards too
// - A selection from outside whose card is hidden (a link in the details) opens the cards that hold it, and shows ended plans for one of them.
//   Only a new selection does: a new answer never opens again what the owner closed
// - Opening a card and the ended switch tell the camera first which card to hold; a selected or focused card is brought into view
"use client"

import { memo, useEffect, useMemo, useRef, useState, type ReactElement } from "react"
import type { Edge, EdgeProps } from "@xyflow/react"
import { DiagramLine } from "@/components/diagram/DiagramLine"
import { DiagramSurface, type DiagramSurfaceHandle } from "@/components/diagram/DiagramSurface"
import { nestCards } from "@/components/diagram/nestedNodes"
import { useFrameRoutes } from "@/components/diagram/useConnectionRoutes"
import { useUnchangedItems } from "@/components/diagram/useUnchangedItems"
import type { Point } from "@/lib/domain/edgeRouting"
import { cn } from "@/lib/utils"
import type { WorkGraph, WorkNode } from "agent-factory/answers"
import { CardActionsContext, PlanGraphCard, type CardActions, type PlanGraphCardNode } from "./PlanGraphCard"
import { CARD_SIZE, FRAME_PADDING, layoutPlanGraph } from "./planGraphLayout"
import { cardSummary, chainOf, planCounts, visibleGraph, type GraphChain, type NodeFacts, type PlanCount, type VisibleGraph } from "./planGraphModel"
import { StateDot } from "./StateDot"

interface PlanGraphSurfaceProps {
  work: WorkGraph
  shownPlanIds: ReadonlySet<string>
  /** Must stay the same object while its content does, as `shownPlanIds`. */
  factsById: ReadonlyMap<string, NodeFacts>
  nowMs: number
  /** An id without a card on the surface lights and dims nothing. */
  selectedId: string | null
  /** Must stay the same function: a new one renders every card. */
  onSelect: (id: string | null) => void
}

type PlanGraphLineEdge = Edge<{
  points: Point[]
  isFulfilled: boolean
  /** Its source runs. */
  isMoving: boolean
  emphasis: "normal" | "lit" | "dimmed"
}, "plan-graph-line">

/** From a dependency to the card waiting for it; React Flow's own end points are ignored. */
const PlanGraphLine = memo(function PlanGraphLine({ data }: EdgeProps<PlanGraphLineEdge>) {
  if (!data) return null
  const { points, isFulfilled, isMoving, emphasis } = data
  return <DiagramLine points={points} pattern={isFulfilled ? "solid" : "dashed"} color={isFulfilled ? "var(--diff-added)" : undefined} isActive={isMoving} emphasis={emphasis} />
}, (previous, next) => previous.data === next.data)

// Module-level so React Flow does not remount every card on each render.
const nodeTypes = { "plan-graph-card": PlanGraphCard }
const edgeTypes = { "plan-graph-line": PlanGraphLine }

const TOOLBAR_BUTTON_CLASS = "h-7 rounded-md px-1.5 text-xs transition-colors hover:bg-hover hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted pointer-coarse:h-11"

/** The plans of `shownPlanIds` as a graph; fills its parent's box. */
export function PlanGraphSurface({ work, shownPlanIds, factsById, nowMs, selectedId, onSelect }: PlanGraphSurfaceProps): ReactElement {
  const [openIds, setOpenIds] = useState<ReadonlySet<string>>(new Set())
  const [areEndedShown, setAreEndedShown] = useState(false)
  const graph = useMemo(() => visibleGraph(work, { shownPlanIds, openIds, areEndedShown, factsById }), [work, shownPlanIds, openIds, areEndedShown, factsById])
  const placedCards = useMemo(() => layoutPlanGraph(graph.cards, graph.connections), [graph])
  const routes = useFrameRoutes(placedCards, graph.connections, FRAME_PADDING)
  const chain = useMemo(() => selectedId === null ? null : chainOf(graph, selectedId), [graph, selectedId])

  const linkedCardIds = useMemo(() => {
    const chainConnections = graph.connections.filter(({ id }) => chain?.connectionIds.has(id))
    return new Set(chainConnections.flatMap(({ source, target }) => [source, target]))
  }, [graph, chain])

  const nodeById = useMemo(() => new Map(work.nodes.map((node) => [node.id, node])), [work])
  const [followedId, setFollowedId] = useState(selectedId)
  if (selectedId !== followedId) {
    setFollowedId(selectedId)
    const [planId, ...innerIds] = pathTo(selectedId, nodeById).map(({ id }) => id)
    if (shownPlanIds.has(planId)) {
      const isPlanDrawn = graph.cards.some(({ id }) => id === planId)
      if (!isPlanDrawn) setAreEndedShown(true)
      const holderIds = [planId, ...innerIds].slice(0, -1)
      if (holderIds.some((id) => !openIds.has(id))) setOpenIds(new Set([...openIds, ...holderIds]))
    }
  }

  const cardDataById = useMemo(() => new Map(graph.cards.map((card) => [card.id, {
    card, summary: cardSummary(card.node, factsById, nodeById, nowMs),
    isSelected: card.id === selectedId, emphasis: cardEmphasis(card.id, chain, linkedCardIds),
  }])), [graph, factsById, nowMs, nodeById, selectedId, chain, linkedCardIds])
  const nodes = useUnchangedItems(useMemo(() => {
    const cardNodes = nestCards(placedCards, ({ id, width, height }) =>
      ({ type: "plan-graph-card" as const, data: cardDataById.get(id)!, measured: { width, height } }))
    // A card's contents right after it, as `placedCards` has them: the order the Tab key walks
    const cardNodeById = new Map(cardNodes.map((node) => [node.id, node]))
    return placedCards.map(({ id }): PlanGraphCardNode => cardNodeById.get(id)!)
  }, [placedCards, cardDataById]))
  const edges = useUnchangedItems(useMemo(() => flowEdges(graph, routes, chain), [graph, routes, chain]))

  const surfaceRef = useRef<DiagramSurfaceHandle<PlanGraphCardNode, PlanGraphLineEdge>>(null)
  // Selecting opens the details, which can take the spot the card was pressed at
  useEffect(() => {
    if (selectedId !== null) surfaceRef.current?.reveal(selectedId, CARD_SIZE)
  }, [selectedId])
  const cardActions = useMemo<CardActions>(() => ({
    onSelect,
    onToggle: (id) => {
      surfaceRef.current?.hold(id)
      setOpenIds((current) => toggled(current, id))
    },
    // Of an open card only the header, where its buttons are: its whole frame can be larger than the box
    onReach: (id) => surfaceRef.current?.reveal(id, CARD_SIZE),
  }), [onSelect])
  const toggleEnded = () => {
    surfaceRef.current?.hold(selectedId)
    setAreEndedShown((current) => !current)
  }

  const counts = useMemo(() => planCounts(work, shownPlanIds, factsById), [work, shownPlanIds, factsById])
  const agentCount = [...shownPlanIds].reduce((count, id) => count + (factsById.get(id)?.agentCount ?? 0), 0)
  const hasToolbar = counts.length > 0 || agentCount > 0 || graph.endedPlanCount > 0

  return (
    <CardActionsContext.Provider value={cardActions}>
      <DiagramSurface<PlanGraphCardNode, PlanGraphLineEdge>
        ref={surfaceRef} label="Plan graph" mode="view" framing="readable-start"
        nodes={nodes} edges={edges} nodeTypes={nodeTypes} edgeTypes={edgeTypes} onPaneClick={() => onSelect(null)}
        toolbar={hasToolbar && <div className="@container flex min-w-0 flex-1 flex-wrap items-center gap-1">
          {counts.map((count) => <CountButton key={count.tone} count={count} selectedId={selectedId} onSelect={onSelect} />)}
          {agentCount > 0 && <span className="px-1.5 text-xs tabular-nums text-ink-subtle">{agentCount} {agentCount === 1 ? "agent" : "agents"}</span>}
          {graph.endedPlanCount > 0 && (
            // In a narrow panel "79 ended", marked while they are shown, so that the counts stay one row
            <button type="button" onClick={toggleEnded}
              className={cn(TOOLBAR_BUTTON_CLASS, "min-w-0 truncate text-ink-subtle", areEndedShown && "@max-md:bg-hover @max-md:text-ink")}>
              <span className="@max-md:sr-only">{areEndedShown ? "Hide " : "Show "}</span>
              {graph.endedPlanCount} ended
              <span className="@max-md:sr-only">{graph.endedPlanCount === 1 ? " plan" : " plans"}</span>
            </button>
          )}
        </div>}
      />
    </CardActionsContext.Provider>
  )
}

/** How many plans are in one state; pressing it walks through them. In a narrow panel the sign alone names the state, as on the cards. */
function CountButton({ count: { tone, label, planIds }, selectedId, onSelect }: {
  count: PlanCount; selectedId: string | null; onSelect: (id: string) => void
}) {
  // -1 for a selection elsewhere, so the walk starts at the first plan
  const nextId = planIds[(planIds.indexOf(selectedId ?? "") + 1) % planIds.length]
  return (
    <button type="button" onClick={() => onSelect(nextId)} className={cn(TOOLBAR_BUTTON_CLASS, "flex items-center gap-1.5 text-ink-muted")}>
      <StateDot tone={tone} />
      <span className="tabular-nums">{planIds.length}<span className="@max-sm:sr-only"> {label}</span></span>
    </button>
  )
}

/** The node and all that hold it, its plan first; empty for no node. */
function pathTo(id: string | null, nodeById: ReadonlyMap<string, WorkNode>): WorkNode[] {
  const path: WorkNode[] = []
  for (let node = nodeById.get(id ?? ""); node; node = nodeById.get(node.parent ?? "")) path.unshift(node)
  return path
}

function toggled(ids: ReadonlySet<string>, id: string): ReadonlySet<string> {
  const next = new Set(ids)
  if (!next.delete(id)) next.add(id)
  return next
}

/** Lit are the cards that lit lines join; what merely holds them or lies in them stays as it is. */
function cardEmphasis(id: string, chain: GraphChain | null, linkedCardIds: ReadonlySet<string>): "normal" | "lit" | "dimmed" {
  if (chain === null || chain.cardIds.size === 0) return "normal"
  if (linkedCardIds.has(id)) return "lit"
  return chain.cardIds.has(id) ? "normal" : "dimmed"
}

function flowEdges(graph: VisibleGraph, routes: ReadonlyMap<string, Point[]>, chain: GraphChain | null): PlanGraphLineEdge[] {
  const titleById = new Map(graph.cards.map((card) => [card.id, card.node.title]))
  const isDimming = chain !== null && chain.cardIds.size > 0
  return graph.connections.flatMap(({ id, source, target, fulfilled, isMoving }) => {
    const points = routes.get(id)
    if (!points) return []
    const emphasis = !isDimming ? "normal" as const : chain.connectionIds.has(id) ? "lit" as const : "dimmed" as const
    return [{
      id, source, target, type: "plan-graph-line" as const,
      ariaLabel: `${titleById.get(target)} waits for ${titleById.get(source)}`,
      data: { points, isFulfilled: fulfilled, isMoving, emphasis },
    }]
  })
}
