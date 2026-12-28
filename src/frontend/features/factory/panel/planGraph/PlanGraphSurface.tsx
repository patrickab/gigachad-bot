// The plan graph on the shared diagram surface: plans from left to right, each opening in place into its waves and tasks, to look at and not to edit.
// - planGraphModel decides what is visible, planGraphLayout where it lies, components/diagram draws the surface, the frames and the lines
//   and routes the connections, those between waves of two plans in the pieces of planGraphCrossings; this joins them and holds what is open and the ended and parked switches
// - The waves of a plan open and close together: what is open is held by `openKey`, so that a wave of a later answer joins them
// - Connections are painted in the order of `edges`: those of the selected card's chain come last, on top of stretches they share
// - Every size is a constant, so nodes carry their measurements from the start: the first frame is final,
//   and there is no copy of the nodes to keep in step with `work`
// - Routes arriving, a new answer and the clock each rebuild every node and edge. `useUnchangedItems` keeps those with the same content
//   the same objects, and cards and lines compare only their `data`: so only what changed renders again, with 1000 cards too
// - A selection from outside whose card is hidden (a link in the details) opens the cards that hold it, and shows ended or parked plans
//   for one of them. Only a new selection does: a new answer never opens again what the owner closed
// - Opening a card and either switch tell the camera first which card to hold; a selected or focused card is brought into view
// - Opening an ended plan that is not loaded loads it (../UnloadedPlan): its card stays closed meanwhile, and the camera holds it until it
//   grows into its frame. A selected card inside it is brought into view once it is drawn
"use client"

import { memo, useEffect, useLayoutEffect, useMemo, useRef, useState, type Dispatch, type ReactElement, type SetStateAction } from "react"
import type { Edge, EdgeProps } from "@xyflow/react"
import { DiagramLine } from "@/components/diagram/DiagramLine"
import { DiagramSurface, type DiagramSurfaceHandle } from "@/components/diagram/DiagramSurface"
import { nestCards } from "@/components/diagram/nestedNodes"
import { useFrameRoutes } from "@/components/diagram/useConnectionRoutes"
import { useUnchangedItems } from "@/components/diagram/useUnchangedItems"
import type { Point } from "@/lib/domain/edgeRouting"
import { cn } from "@/lib/utils"
import type { WorkGraph, WorkNode } from "agent-factory/answers"
import { usePlanLoads, type UnloadedPlans } from "../UnloadedPlan"
import { CardActionsContext, PlanGraphCard, type CardActions, type PartLoad, type PlanGraphCardNode } from "./PlanGraphCard"
import { joinPieces, splitAtBorders } from "./planGraphCrossings"
import { CARD_SIZE, FRAME_PADDING, layoutPlanGraph } from "./planGraphLayout"
import { cardSummary, chainOf, isParked, pathTo, planCounts, visibleGraph, type GraphCard, type GraphChain, type NodeFacts, type PlanCount, type VisibleGraph } from "./planGraphModel"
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
  /** The ended plans whose waves `work` lacks; null when it holds all. */
  unloadedPlans?: UnloadedPlans | null
  /** The plan the graph is about: it starts with its waves in sight, and no switch hides ended or parked plans. */
  focusPlanId?: string | null
}

const loadNothing = async () => {}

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

const TOOLBAR_BUTTON_CLASS = "h-7 rounded-md px-1.5 text-xs transition-colors hover:bg-hover hover:text-ink pointer-coarse:h-11"

/** The plans of `shownPlanIds` as a graph; fills its parent's box. */
export function PlanGraphSurface({ work, shownPlanIds, factsById, nowMs, selectedId, onSelect, unloadedPlans = null, focusPlanId = null }: PlanGraphSurfaceProps): ReactElement {
  const hasFocusPlan = focusPlanId !== null
  const [openKeys, setOpenKeys] = useState<ReadonlySet<string>>(() => new Set(hasFocusPlan ? [focusPlanId] : []))
  const [areEndedShown, setAreEndedShown] = useState(hasFocusPlan)
  const [areParkedShown, setAreParkedShown] = useState(hasFocusPlan)
  const openIds = useMemo(() => new Set(work.nodes.filter((node) => openKeys.has(openKey(node))).map(({ id }) => id)), [work, openKeys])
  const settledPlans = unloadedPlans?.settledById
  const graph = useMemo(() => visibleGraph(work, { shownPlanIds, openIds, areEndedShown, areParkedShown, factsById, settledPlans }),
    [work, shownPlanIds, openIds, areEndedShown, areParkedShown, factsById, settledPlans])
  const awaitedPlanIds = graph.cards.filter((card) => card.isAwaitingPart).map(({ id }) => id)
  const { failures: loadFailures, retry: retryLoad } = usePlanLoads(awaitedPlanIds, unloadedPlans?.loadPlan ?? loadNothing)
  const placedCards = useMemo(() => layoutPlanGraph(graph.cards, graph.connections), [graph])
  const routable = useMemo(() => splitAtBorders(placedCards, graph.connections), [placedCards, graph])
  const pieceRoutes = useFrameRoutes(routable.cards, routable.pieces, FRAME_PADDING)
  const routes = useMemo(() => joinPieces(routable.pieceIdsByConnection, pieceRoutes), [routable, pieceRoutes])
  const chain = useMemo(() => selectedId === null ? null : chainOf(graph, selectedId), [graph, selectedId])

  const linkedCardIds = useMemo(() => {
    const chainConnections = graph.connections.filter(({ id }) => chain?.connectionIds.has(id))
    return new Set(chainConnections.flatMap(({ source, target }) => [source, target]))
  }, [graph, chain])

  const nodeById = useMemo(() => new Map(work.nodes.map((node) => [node.id, node])), [work])
  // With a focus plan, also a card selected from the start is brought into sight
  const [followedId, setFollowedId] = useState(hasFocusPlan ? null : selectedId)
  if (selectedId !== followedId) {
    setFollowedId(selectedId)
    const path = pathTo(selectedId, nodeById)
    const plan = path.at(0)
    if (plan && shownPlanIds.has(plan.id)) {
      const isPlanDrawn = graph.cards.some(({ id }) => id === plan.id)
      if (!isPlanDrawn) (isParked(plan) ? setAreParkedShown : setAreEndedShown)(true)
      const holderKeys = path.slice(0, -1).map(openKey)
      if (holderKeys.some((key) => !openKeys.has(key))) setOpenKeys(new Set([...openKeys, ...holderKeys]))
    }
  }

  const cardDataById = useMemo(() => new Map(graph.cards.map((card) => [card.id, {
    card, summary: cardSummary(card.node, factsById, nodeById, nowMs),
    isSelected: card.id === selectedId, emphasis: cardEmphasis(card.id, chain, linkedCardIds), partLoad: partLoadOf(card, loadFailures),
  }])), [graph, factsById, nowMs, nodeById, selectedId, chain, linkedCardIds, loadFailures])
  const nodes = useUnchangedItems(useMemo(() => {
    const cardNodes = nestCards(placedCards, ({ id, width, height }) =>
      ({ type: "plan-graph-card" as const, data: cardDataById.get(id)!, measured: { width, height } }))
    // A card's contents right after it, as `placedCards` has them: the order the Tab key walks
    const cardNodeById = new Map(cardNodes.map((node) => [node.id, node]))
    return placedCards.map(({ id }): PlanGraphCardNode => cardNodeById.get(id)!)
  }, [placedCards, cardDataById]))
  const edges = useUnchangedItems(useMemo(() => flowEdges(graph, routes, chain), [graph, routes, chain]))

  const surfaceRef = useRef<DiagramSurfaceHandle<PlanGraphCardNode, PlanGraphLineEdge>>(null)
  const revealedId = useRef<string | null>(null)
  // Selecting opens the details, which can take the spot the card was pressed at
  useEffect(() => {
    if (selectedId === revealedId.current) return
    const isDrawn = graph.cards.some(({ id }) => id === selectedId)
    revealedId.current = isDrawn ? selectedId : null
    if (selectedId !== null && isDrawn) surfaceRef.current?.reveal(selectedId, CARD_SIZE)
  }, [selectedId, graph])
  const openedId = useRef<string | null>(null)
  // Again after every drawing, as each uses a hold up: its waves can come after any of them
  useEffect(() => {
    if (graph.cards.some((card) => card.isAwaitingPart && card.id === openedId.current)) surfaceRef.current?.hold(openedId.current)
  }, [graph, nodes])
  // A ref, so that `cardActions` stays the same object across answers
  const nodeByIdRef = useRef(nodeById)
  useLayoutEffect(() => {
    nodeByIdRef.current = nodeById
  }, [nodeById])
  const cardActions = useMemo<CardActions>(() => ({
    onSelect,
    onToggle: (id) => {
      openedId.current = id
      surfaceRef.current?.hold(id)
      const key = openKey(nodeByIdRef.current.get(id)!)
      setOpenKeys((current) => toggled(current, key))
    },
    // Of an open card only the header, where its buttons are: its whole frame can be larger than the box
    onReach: (id) => surfaceRef.current?.reveal(id, CARD_SIZE),
    onRetryLoad: retryLoad,
  }), [onSelect, retryLoad])
  const toggleSwitch = (setAreShown: Dispatch<SetStateAction<boolean>>) => {
    surfaceRef.current?.hold(selectedId)
    setAreShown((current) => !current)
  }

  const counts = useMemo(() => planCounts(work, shownPlanIds, factsById), [work, shownPlanIds, factsById])
  const countedPlanIds = [...shownPlanIds].filter((id) => nodeById.get(id)?.state !== "parked")
  const agentCount = countedPlanIds.reduce((count, id) => count + (factsById.get(id)?.agentCount ?? 0), 0)
  // Around one plan there is nothing to walk through, and selecting a card there opens its page
  const hasToolbar = !hasFocusPlan && (counts.length > 0 || agentCount > 0 || graph.endedPlanCount + graph.parkedPlanCount > 0)
  // Selecting the selected card again would open its page
  const walkTo = (id: string) => id === selectedId ? surfaceRef.current?.reveal(id, CARD_SIZE) : onSelect(id)

  return (
    <CardActionsContext.Provider value={cardActions}>
      <DiagramSurface<PlanGraphCardNode, PlanGraphLineEdge>
        ref={surfaceRef} label="Plan graph" mode="view" framing="readable-start"
        nodes={nodes} edges={edges} nodeTypes={nodeTypes} edgeTypes={edgeTypes} onPaneClick={() => onSelect(null)}
        toolbar={hasToolbar && <div className="@container flex min-w-0 flex-1 flex-wrap items-center gap-1">
          {counts.map((count) => <CountButton key={count.tone} count={count} selectedId={selectedId} onWalkTo={walkTo} />)}
          {agentCount > 0 && <span className="px-1.5 text-xs tabular-nums text-ink-subtle">{agentCount} {agentCount === 1 ? "agent" : "agents"}</span>}
          <PlanSwitch kind="ended" planCount={graph.endedPlanCount} areShown={areEndedShown} onToggle={() => toggleSwitch(setAreEndedShown)} />
          <PlanSwitch kind="parked" planCount={graph.parkedPlanCount} areShown={areParkedShown} onToggle={() => toggleSwitch(setAreParkedShown)} />
        </div>}
      />
    </CardActionsContext.Provider>
  )
}

/** How many plans are in one state; pressing it walks through them. In a narrow panel the sign alone names the state, as on the cards. */
function CountButton({ count: { tone, label, planIds }, selectedId, onWalkTo }: {
  count: PlanCount; selectedId: string | null; onWalkTo: (id: string) => void
}) {
  // -1 for a selection elsewhere, so the walk starts at the first plan
  const nextId = planIds[(planIds.indexOf(selectedId ?? "") + 1) % planIds.length]
  return (
    <button type="button" onClick={() => onWalkTo(nextId)} className={cn(TOOLBAR_BUTTON_CLASS, "flex items-center gap-1.5 text-ink-muted")}>
      <StateDot tone={tone} />
      <span className="tabular-nums">{planIds.length}<span className="@max-sm:sr-only"> {label}</span></span>
    </button>
  )
}

/** Shows or hides the plans of one kind; nothing without such plans. */
function PlanSwitch({ kind, planCount, areShown, onToggle }: {
  kind: "ended" | "parked"; planCount: number; areShown: boolean; onToggle: () => void
}) {
  if (planCount === 0) return null
  // In a narrow panel "79 ended", marked while they are shown, so that the counts stay one row
  return (
    <button type="button" onClick={onToggle}
      className={cn(TOOLBAR_BUTTON_CLASS, "min-w-0 truncate text-ink-subtle", areShown && "@max-md:bg-hover @max-md:text-ink")}>
      <span className="@max-md:sr-only">{areShown ? "Hide " : "Show "}</span>
      {planCount} {kind}
      <span className="@max-md:sr-only">{planCount === 1 ? " plan" : " plans"}</span>
    </button>
  )
}

/** Where the load of an opened plan stands; null for a card that waits for none. */
function partLoadOf({ id, isAwaitingPart }: GraphCard, failures: ReadonlyMap<string, string>): PartLoad | null {
  return isAwaitingPart ? { failure: failures.get(id) ?? null } : null
}

/** What opens and closes a card: the waves of one plan share it, every other card has its own. */
function openKey({ kind, id, parent }: WorkNode): string {
  return kind === "wave" ? `waves of ${parent}` : id
}

function toggled(keys: ReadonlySet<string>, key: string): ReadonlySet<string> {
  const next = new Set(keys)
  if (!next.delete(key)) next.add(key)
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
  const edges = graph.connections.flatMap(({ id, source, target, fulfilled, isMoving }) => {
    const points = routes.get(id)
    if (!points) return []
    const emphasis = !isDimming ? "normal" as const : chain.connectionIds.has(id) ? "lit" as const : "dimmed" as const
    return [{
      id, source, target, type: "plan-graph-line" as const,
      ariaLabel: `${titleById.get(target)} waits for ${titleById.get(source)}`,
      data: { points, isFulfilled: fulfilled, isMoving, emphasis },
    }]
  })
  // Painted in this order: the chain on top
  return edges.sort((a, b) => Number(a.data.emphasis === "lit") - Number(b.data.emphasis === "lit"))
}
