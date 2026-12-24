// Routes a diagram's connections around its cards. Routing everything can take
// seconds on a dense diagram, so it only happens when a card rectangle or a
// connection changed, and once at the end of a card drag. During the drag only
// the dragged cards' connections are routed. Works with lib/domain/edgeRouting
// (libavoid); expects the node list of nestedNodes, parents before their children.
//
// useFrameRoutes is the other way in, for a read-only diagram that knows every
// card's size and joins only cards of the same frame: it routes each frame by
// itself and only when something inside that frame changed.
import { useEffect, useMemo, useState } from "react"
import type { Node } from "@xyflow/react"
import { edgeAttachments, loadRouter, orthogonalRoute, routeEdges, type EdgeAttachment, type Point, type Rect, type RouteCard, type RoutingStyle } from "@/lib/domain/edgeRouting"
import { routeCards, type NestableCard, type RoutableNode } from "./nestedNodes"

export interface DiagramConnection {
  id: string
  source: string
  target: string
  /** Offset of a point the route must pass, see `bendPoint`; absent or 0 routes freely. */
  bend?: number
}

type Attachments = ReadonlyMap<string, EdgeAttachment>

export interface ConnectionRoutes {
  /** The live cards in absolute coordinates. */
  cards: RouteCard[]
  /** Where each connection meets its two cards while it has no route. */
  attachments: Attachments
  /** Routes clear of every card a connection does not join; null until the router has loaded. */
  routes: ReadonlyMap<string, Point[]> | null
}

/** Keeps the previous object while the plain JSON data in it is unchanged. */
function useStableData<T>(data: T): T {
  const json = JSON.stringify(data)
  return useMemo(() => JSON.parse(json) as T, [json])
}

/** The cards a drag moves: the dragged ones and everything inside them. Relies on parents coming before their children. */
function draggedCardIds(nodes: readonly Node[]): string[] {
  const dragged = new Set<string>()
  for (const node of nodes) {
    const isInsideDragged = node.parentId !== undefined && dragged.has(node.parentId)
    if (node.dragging || isInsideDragged) dragged.add(node.id)
  }
  return [...dragged]
}

const routeConnections = (cards: readonly RouteCard[], connections: ReadonlyArray<Required<DiagramConnection>>, attachments: Attachments) =>
  routeEdges(cards, connections.map((connection) => ({
    ...connection, sourcePoint: attachments.get(connection.id)?.source, targetPoint: attachments.get(connection.id)?.target,
  })))

/** Whether libavoid has loaded; stays false if it cannot. */
function useRouterReady(): boolean {
  const [routerReady, setRouterReady] = useState(false)
  useEffect(() => {
    let live = true
    void loadRouter().then((ready) => { if (live) setRouterReady(ready) })
    return () => { live = false }
  }, [])
  return routerReady
}

/** Where the connections between the live flow nodes run. The arguments may be new objects on every render. */
export function useConnectionRoutes(nodes: readonly RoutableNode[], connections: readonly DiagramConnection[]): ConnectionRoutes {
  // React Flow hands over a new node list even for a selection click, and a saved edit brings new edge objects.
  const cards = useStableData(routeCards(nodes))
  const stableConnections = useStableData(connections.map(({ id, source, target, bend = 0 }) => ({ id, source, target, bend })))
  const draggedIds = useStableData(draggedCardIds(nodes))
  const attachments = useMemo(() => edgeAttachments(cards, stableConnections), [cards, stableConnections])
  // Until libavoid has loaded (or if it cannot), connections take the unrouted shapes.
  const routerReady = useRouterReady()
  // The full routing stays at the cards as they were before a drag until the drag ends.
  const isDragging = draggedIds.length > 0
  const [cardsBeforeDrag, setCardsBeforeDrag] = useState(cards)
  if (!isDragging && cardsBeforeDrag !== cards) setCardsBeforeDrag(cards)
  const settledCards = isDragging ? cardsBeforeDrag : cards
  const settledRoutes = useMemo(
    () => routerReady ? routeConnections(settledCards, stableConnections, edgeAttachments(settledCards, stableConnections)) : null,
    [routerReady, settledCards, stableConnections],
  )
  const routes = useMemo(() => {
    if (!settledRoutes || draggedIds.length === 0) return settledRoutes
    const dragged = new Set(draggedIds)
    const draggedConnections = stableConnections.filter(({ source, target }) => dragged.has(source) || dragged.has(target))
    const liveRoutes = routeConnections(cards, draggedConnections, attachments)
    return new Map([...settledRoutes, ...liveRoutes ?? []])
  }, [settledRoutes, draggedIds, stableConnections, cards, attachments])
  return { cards, attachments, routes }
}

// Tighter than the default, for the narrow gaps between the columns of a layered layout.
const FRAME_ROUTING: RoutingStyle = { sides: "rightward", clearance: 10, nudgeGap: 6 }

type Routes = ReadonlyMap<string, Point[]>

// Longer than any route would go to get around a wall.
const WALL_OVERHANG = 100_000

/**
 * Obstacles that keep a crowded frame's routes inside it.
 *
 * - Right behind the last target, else a route runs around the last column, out of the frame and back
 * - Above and below the cards at `padding`, so routes stay off the frame's header; null for the outermost cards, which no frame holds
 */
function frameWalls(cards: readonly RouteCard[], connections: readonly DiagramConnection[], padding: number | null): RouteCard[] {
  const targetIds = new Set(connections.map((connection) => connection.target))
  const right = Math.max(...cards.filter((card) => targetIds.has(card.id)).map((card) => card.x + card.width))
  const top = Math.min(...cards.map((card) => card.y))
  const bottom = Math.max(...cards.map((card) => card.y + card.height))
  const wall = (id: string, rect: Rect): RouteCard => ({ id, ...rect, parent: null, compound: false })
  const behindTargets = wall("wall behind targets", { x: right + 1, y: top - WALL_OVERHANG, width: 1, height: bottom - top + 2 * WALL_OVERHANG })
  if (padding === null) return [behindTargets]
  const acrossFrame = { x: -WALL_OVERHANG, width: right + 2 * WALL_OVERHANG, height: 1 }
  return [
    behindTargets,
    wall("wall above cards", { ...acrossFrame, y: top - padding - 1 }),
    wall("wall below cards", { ...acrossFrame, y: bottom + padding }),
  ]
}

/** Routes one frame's connections, keeping each frame's last result: the same cards and connections are not routed again. */
function createFrameRouter() {
  const lastByFrame = new Map<string | null, { input: string, routes: Routes }>()
  return (frameId: string | null, cards: RouteCard[], connections: DiagramConnection[], framePadding: number, isRouterReady: boolean): Routes => {
    const input = JSON.stringify([isRouterReady, framePadding, cards, connections])
    const last = lastByFrame.get(frameId)
    if (last?.input === input) return last.routes
    const edges = connections.map(({ id, source, target, bend = 0 }) => ({ id, source, target, bend }))
    const unrouted = [...edgeAttachments(cards, edges)].map(([id, { source, target }]) => [id, orthogonalRoute(source, target, 0).points] as const)
    const walls = frameWalls(cards, connections, frameId === null ? null : framePadding)
    const routed = isRouterReady ? routeEdges([...cards, ...walls], edges, FRAME_ROUTING) : null
    const routes = new Map([...unrouted, ...routed ?? []])
    lastByFrame.set(frameId, { input, routes })
    return routes
  }
}

/**
 * Routes for connections from left to right between cards of the same frame, by connection id in absolute coordinates.
 *
 * - An open frame is an obstacle like any card for its siblings; its contents are routed apart
 * - Routes are kept relative to their frame, so a frame that moves as a whole is not routed again
 * - `framePadding`: the free space above and below a frame's contents, which its routes may use but not leave
 * - Until the router has loaded, connections run straight to their cards
 */
export function useFrameRoutes(cards: readonly NestableCard[], connections: readonly DiagramConnection[], framePadding: number): Routes {
  const isRouterReady = useRouterReady()
  const [routeFrame] = useState(createFrameRouter)
  return useMemo(() => {
    const cardById = new Map(cards.map((card) => [card.id, card]))
    const frames = new Map<string | null, { origin: Point, cards: RouteCard[], connections: DiagramConnection[] }>()
    for (const { id, parent = null, position, width, height } of cards) {
      const origin = (parent === null ? undefined : cardById.get(parent)?.position) ?? { x: 0, y: 0 }
      const frame = frames.get(parent) ?? { origin, cards: [], connections: [] }
      frames.set(parent, frame)
      frame.cards.push({ id, x: position.x - origin.x, y: position.y - origin.y, width, height, parent: null, compound: false })
    }
    for (const connection of connections) frames.get(cardById.get(connection.target)?.parent ?? null)?.connections.push(connection)
    const routes = new Map<string, Point[]>()
    for (const [frameId, { origin, cards: frameCards, connections: frameConnections }] of frames) {
      if (frameConnections.length === 0) continue
      for (const [id, points] of routeFrame(frameId, frameCards, frameConnections, framePadding, isRouterReady)) {
        routes.set(id, points.map(({ x, y }) => ({ x: x + origin.x, y: y + origin.y })))
      }
    }
    return routes
  }, [cards, connections, framePadding, isRouterReady, routeFrame])
}
