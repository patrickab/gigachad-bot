// Where the architecture diagram's connections run. Routing everything can take
// seconds on a dense diagram, so it only happens when a card rectangle or a
// connection changed, and once at the end of a card drag. During the drag only
// the dragged cards' connections are routed. Works with lib/domain/edgeRouting
// (libavoid) and hands its result to ArchitectureEdge through a context.
import { useCallback, useEffect, useMemo, useState } from "react"
import { edgeAttachments, loadRouter, routeEdges, type EdgeAttachment, type EdgeStyle, type RouteCard } from "@/lib/domain/edgeRouting"
import type { DiagramEdge } from "./diagramGraph"
import { routeCards, type GraphFlowInstance, type GraphFlowNode } from "./architectureFlow"
import type { EdgeEdits, EdgeGeometry } from "./ArchitectureEdge"

interface Connection { id: string, source: string, target: string, bend: number }

/** Keeps the previous object while the plain JSON data in it is unchanged. */
function useStableData<T>(data: T): T {
  const json = JSON.stringify(data)
  return useMemo(() => JSON.parse(json) as T, [json])
}

/** The cards a drag moves: the dragged ones and everything inside them. Relies on parents coming before their children. */
function draggedCardIds(nodes: readonly GraphFlowNode[]): string[] {
  const dragged = new Set<string>()
  for (const node of nodes) {
    const isInsideDragged = node.parentId !== undefined && dragged.has(node.parentId)
    if (node.dragging || isInsideDragged) dragged.add(node.id)
  }
  return [...dragged]
}

const routeConnections = (cards: readonly RouteCard[], connections: readonly Connection[], attachments: ReadonlyMap<string, EdgeAttachment>) =>
  routeEdges(cards, connections.map((connection) => ({
    ...connection, sourcePoint: attachments.get(connection.id)?.source, targetPoint: attachments.get(connection.id)?.target,
  })))

/**
 * Where the surface's connections run: card rectangles from the live flow
 * nodes, edge attachments and libavoid routes, and the edits an edge may make
 * (absent when read-only), including the bend preview of a drag in progress.
 */
export function useEdgeGeometry({ nodes, edges, edgeStyle, flow, readOnly, onPathChange, onLabelChange }: {
  nodes: readonly GraphFlowNode[]
  edges: readonly DiagramEdge[]
  edgeStyle: EdgeStyle
  flow: GraphFlowInstance | null
  readOnly: boolean
  onPathChange: EdgeEdits["onPathChange"]
  onLabelChange: EdgeEdits["onLabelChange"]
}) {
  const toFlowPoint = useCallback((x: number, y: number) => flow?.screenToFlowPosition({ x, y }), [flow])
  const [bendPreview, setBendPreview] = useState<{ id: string, bend: number } | null>(null)
  const previewBend = useCallback((id: string, bend: number | null) => setBendPreview(bend === null ? null : { id, bend }), [])
  const edit = useMemo<EdgeEdits | undefined>(() => readOnly ? undefined : {
    onPathChange,
    onLabelChange,
    toFlowPoint,
    onBendPreview: previewBend,
  }, [onPathChange, onLabelChange, previewBend, readOnly, toFlowPoint])
  // React Flow hands over a new node list even for a selection click, and a saved edit brings new edge objects.
  const cards = useStableData(routeCards(nodes))
  const connections = useStableData(edges.map((edge): Connection => ({
    id: edge.id, source: edge.source, target: edge.target,
    bend: bendPreview?.id === edge.id ? bendPreview.bend : edge.path?.bend ?? 0,
  })))
  const draggedIds = useStableData(draggedCardIds(nodes))
  const attachments = useMemo(() => edgeAttachments(cards, connections), [cards, connections])
  // Until libavoid has loaded (or if it cannot), connections take the unrouted shapes.
  const [routerReady, setRouterReady] = useState(false)
  useEffect(() => {
    let live = true
    void loadRouter().then((ready) => { if (live) setRouterReady(ready) })
    return () => { live = false }
  }, [])
  // The full routing stays at the cards as they were before a drag until the drag ends.
  const isDragging = draggedIds.length > 0
  const [cardsBeforeDrag, setCardsBeforeDrag] = useState(cards)
  if (!isDragging && cardsBeforeDrag !== cards) setCardsBeforeDrag(cards)
  const settledCards = isDragging ? cardsBeforeDrag : cards
  const settledRoutes = useMemo(
    () => routerReady ? routeConnections(settledCards, connections, edgeAttachments(settledCards, connections)) : null,
    [routerReady, settledCards, connections],
  )
  const routes = useMemo(() => {
    if (!settledRoutes || draggedIds.length === 0) return settledRoutes
    const dragged = new Set(draggedIds)
    const draggedConnections = connections.filter(({ source, target }) => dragged.has(source) || dragged.has(target))
    const liveRoutes = routeConnections(cards, draggedConnections, attachments)
    return new Map([...settledRoutes, ...liveRoutes ?? []])
  }, [settledRoutes, draggedIds, connections, cards, attachments])
  const edgeGeometry = useMemo<EdgeGeometry>(() => ({
    edgeStyle, cards: new Map(cards.map((card) => [card.id, card])), attachments, routes, bendPreview, edit,
  }), [edgeStyle, cards, attachments, routes, bendPreview, edit])
  return { cards, edgeGeometry }
}
