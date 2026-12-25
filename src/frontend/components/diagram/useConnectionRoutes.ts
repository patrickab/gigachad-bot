// Routes a diagram's connections around its cards. Routing everything can take
// seconds on a dense diagram, so lib/domain/edgeRouting does it in the
// background and only when a card rectangle or a connection changed. Until a
// route arrives, a connection keeps its last one, stretched after its cards.
//
// useConnectionRoutes is for a live diagram; it expects the node list of
// nestedNodes, parents before their children. A card drag routes only the dragged
// cards' connections, a bend drag only the bent one, both in a router of their
// own; the drop routes all.
//
// useFrameRoutes is the other way in, for a read-only diagram that knows every
// card's size and joins only cards of the same frame, from left to right: it
// routes each frame by itself and only when something inside that frame changed.
// Connections to the same card share their last stretch, also before the first
// route arrives, when they step around the cards.
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react"
import type { Node } from "@xyflow/react"
import {
  RIGHTWARD_ROUTING, edgeAttachments, isClearOfCards, loadRouter, requestRoutes, steppedRoute, stretchedRoute,
  type EdgeAttachment, type Point, type Rect, type RouteCard, type RouteEnds, type RouteInput, type RouterName, type Routes,
} from "@/lib/domain/edgeRouting"
import { routeCards, type NestableCard, type RoutableNode } from "./nestedNodes"

export interface DiagramConnection {
  id: string
  source: string
  target: string
  /** Offset of a point the route must pass, see `bendPoint`; absent or 0 routes freely. */
  bend?: number
}

type Connection = Required<DiagramConnection>

type Attachments = ReadonlyMap<string, EdgeAttachment>

export interface ConnectionRoutes {
  /** The live cards in absolute coordinates. */
  cards: RouteCard[]
  /** Where each connection meets its two cards while it has no route. */
  attachments: Attachments
  /** Routes clear of every card a connection does not join, soon after each change; null until the first arrive. */
  routes: Routes | null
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

/** Whether connections can be routed; stays false if they cannot. */
function useRouterReady(): boolean {
  const [routerReady, setRouterReady] = useState(false)
  useEffect(() => {
    let live = true
    void loadRouter().then((ready) => { if (live) setRouterReady(ready) })
    return () => { live = false }
  }, [])
  return routerReady
}

interface RoutingJob {
  /** Equal for jobs that route the same: a running one is not queued again. */
  key: unknown
  input: RouteInput
  onRoutes: (routes: Routes | null) => void
}

interface RoutingQueue {
  /** Runs these next, instead of all that still waits. */
  replaceWaiting: (jobs: RoutingJob[]) => void
}

/** Runs one job at a time, so outdated ones never pile up in the router. */
function createRoutingQueue(router: RouterName): RoutingQueue {
  let running: RoutingJob | undefined
  let waiting: RoutingJob[] = []
  const runNext = async () => {
    while ((running = waiting.shift())) running.onRoutes(await requestRoutes(router, running.input))
  }
  return {
    replaceWaiting: (jobs) => {
      waiting = jobs.filter((job) => job.key !== running?.key)
      if (!running) void runNext()
    },
  }
}

/** A queue of this component; what waits is dropped at unmount. */
function useRoutingQueue(router: RouterName): RoutingQueue {
  const [queue] = useState(() => createRoutingQueue(router))
  useEffect(() => () => queue.replaceWaiting([]), [queue])
  return queue
}

/** A route with what it was computed for. */
interface DrawnRoute {
  points: Point[]
  ends: RouteEnds
  connection: Connection
  /** Routed during a drag, with only the connections that drag moves. */
  isQuick: boolean
}

function drawnRoutes(routes: Routes, cards: readonly RouteCard[], connections: readonly Connection[], isQuick: boolean): Map<string, DrawnRoute> {
  const cardById = new Map(cards.map((card) => [card.id, card]))
  return new Map(connections.flatMap((connection) => {
    const points = routes.get(connection.id)
    const source = cardById.get(connection.source)
    const target = cardById.get(connection.target)
    return points && source && target ? [[connection.id, { points, ends: { source, target }, connection, isQuick }] as const] : []
  }))
}

const isSameRect = (a: Rect, b: Rect) => a.x === b.x && a.y === b.y && a.width === b.width && a.height === b.height

/** The drawn route at its cards' current places; undefined when it joined other cards. */
function currentRoute(drawn: DrawnRoute | undefined, connection: DiagramConnection, cardById: ReadonlyMap<string, RouteCard>): Point[] | undefined {
  const source = cardById.get(connection.source)
  const target = cardById.get(connection.target)
  const joinsSameCards = drawn?.connection.source === connection.source && drawn.connection.target === connection.target
  if (!drawn || !source || !target || !joinsSameCards) return undefined
  const isUnmoved = isSameRect(drawn.ends.source, source) && isSameRect(drawn.ends.target, target)
  return isUnmoved ? drawn.points : stretchedRoute(drawn.points, drawn.ends, { source, target })
}

/** The diagram with the cards where they were before a running drag. */
interface SettledDiagram { cards: RouteCard[], connections: Connection[] }

/** The diagram as it is now. */
interface LiveDiagram extends SettledDiagram {
  draggedIds: readonly string[]
  settled: SettledDiagram
}

const routeInput = (cards: readonly RouteCard[], connections: readonly Connection[], attachments: Attachments): RouteInput => ({
  cards,
  edges: connections.map((connection) => ({
    ...connection, sourcePoint: attachments.get(connection.id)?.source, targetPoint: attachments.get(connection.id)?.target,
  })),
})

const joinsAnyOf = (cardIds: readonly string[], { source, target }: Connection) => cardIds.includes(source) || cardIds.includes(target)

/** What a drag moves: the dragged cards' connections, or the one connection whose bend changed. */
function connectionsMovedByDrag(live: LiveDiagram, previousConnections: readonly Connection[]): Connection[] {
  if (live.draggedIds.length > 0) return live.connections.filter((connection) => joinsAnyOf(live.draggedIds, connection))
  if (live.connections === previousConnections) return []
  const previousById = new Map(previousConnections.map((connection) => [connection.id, connection]))
  const bent = live.connections.filter(({ id, bend }) => previousById.has(id) && previousById.get(id)!.bend !== bend)
  // Many at once is no drag but a new connection style, as slow to route as the whole diagram
  return bent.length === 1 ? bent : []
}

const hasSameCards = (a: readonly RouteCard[], b: readonly RouteCard[]) => a.length === b.length && a.every((card, index) => card.id === b[index].id)

/** The latest routes of the live diagram, by connection id; null until the first arrive. */
function useDrawnRoutes(live: LiveDiagram, attachments: Attachments): ReadonlyMap<string, DrawnRoute> | null {
  const isRouterReady = useRouterReady()
  const settledQueue = useRoutingQueue("settled")
  const quickQueue = useRoutingQueue("quick")
  const [drawn, setDrawn] = useState<ReadonlyMap<string, DrawnRoute> | null>(null)
  // What a result finds when it arrives
  const liveRef = useRef(live)
  useLayoutEffect(() => { liveRef.current = live }, [live])
  const drawnDiagramRef = useRef<SettledDiagram | null>(null)

  const { settled } = live
  useEffect(() => {
    if (!isRouterReady) return
    const { cards, connections } = settled
    settledQueue.replaceWaiting([{
      key: settled,
      input: routeInput(cards, connections, edgeAttachments(cards, connections)),
      onRoutes: (routes) => {
        const { settled: settledNow, draggedIds } = liveRef.current
        if (!routes || settledNow !== settled) return
        drawnDiagramRef.current = settled
        setDrawn((current) => {
          const routesOfDrag = [...current ?? []].filter(([, route]) => route.isQuick && joinsAnyOf(draggedIds, route.connection))
          return new Map([...drawnRoutes(routes, cards, connections, false), ...routesOfDrag])
        })
      },
    }])
  }, [isRouterReady, settled, settledQueue])

  const previousConnectionsRef = useRef(live.connections)
  useEffect(() => {
    const moved = connectionsMovedByDrag(live, previousConnectionsRef.current)
    previousConnectionsRef.current = live.connections
    if (!isRouterReady || moved.length === 0) return quickQueue.replaceWaiting([])
    quickQueue.replaceWaiting([{
      key: live,
      input: routeInput(live.cards, moved, attachments),
      onRoutes: (routes) => {
        const now = liveRef.current
        // The drag may have gone on meanwhile, the route is stretched to where it is now
        const isSameDrag = now.draggedIds === live.draggedIds && hasSameCards(now.cards, live.cards)
        const isSettled = now.draggedIds.length === 0 && drawnDiagramRef.current === now.settled
        if (!routes || !isSameDrag || isSettled) return
        // One the router found no way for loses its last route: that ran for another place or bend
        const unmoved = (current: ReadonlyMap<string, DrawnRoute> | null) => [...current ?? []].filter(([id]) => !moved.some((connection) => connection.id === id))
        setDrawn((current) => new Map([...unmoved(current), ...drawnRoutes(routes, live.cards, moved, true)]))
      },
    }])
  }, [isRouterReady, live, attachments, quickQueue])

  return drawn
}

/**
 * Where the connections between the live flow nodes run. The arguments may be new objects on every render.
 *
 * A connection whose bend just changed keeps its last route until one through the new bend arrives.
 */
export function useConnectionRoutes(nodes: readonly RoutableNode[], connections: readonly DiagramConnection[]): ConnectionRoutes {
  // React Flow hands over a new node list even for a selection click, and a saved edit brings new edge objects.
  const cards = useStableData(routeCards(nodes))
  const stableConnections = useStableData(connections.map(({ id, source, target, bend = 0 }) => ({ id, source, target, bend })))
  const draggedIds = useStableData(draggedCardIds(nodes))
  const attachments = useMemo(() => edgeAttachments(cards, stableConnections), [cards, stableConnections])
  // The full routing stays at the cards as they were before a drag until the drag ends.
  const isDragging = draggedIds.length > 0
  const [cardsBeforeDrag, setCardsBeforeDrag] = useState(cards)
  if (!isDragging && cardsBeforeDrag !== cards) setCardsBeforeDrag(cards)
  const settledCards = isDragging ? cardsBeforeDrag : cards
  const settled = useMemo<SettledDiagram>(() => ({ cards: settledCards, connections: stableConnections }), [settledCards, stableConnections])
  const live = useMemo<LiveDiagram>(() => ({ cards, connections: stableConnections, draggedIds, settled }), [cards, stableConnections, draggedIds, settled])

  const drawn = useDrawnRoutes(live, attachments)
  const routes = useMemo(() => {
    if (!drawn) return null
    const cardById = new Map(cards.map((card) => [card.id, card]))
    return new Map(stableConnections.flatMap((connection) => {
      const points = currentRoute(drawn.get(connection.id), connection, cardById)
      return points ? [[connection.id, points] as const] : []
    }))
  }, [drawn, cards, stableConnections])
  return { cards, attachments, routes }
}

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

/** One frame's cards, relative to its corner, and the connections between them. */
interface Frame {
  id: string | null
  origin: Point
  cards: RouteCard[]
  connections: Connection[]
}

/** The frames that hold connections, the outermost first. */
function connectedFrames(cards: readonly NestableCard[], connections: readonly DiagramConnection[]): Frame[] {
  const cardById = new Map(cards.map((card) => [card.id, card]))
  const frames = new Map<string | null, Frame>()
  for (const { id, parent = null, position, width, height } of cards) {
    const origin = (parent === null ? undefined : cardById.get(parent)?.position) ?? { x: 0, y: 0 }
    const frame = frames.get(parent) ?? { id: parent, origin, cards: [], connections: [] }
    frames.set(parent, frame)
    frame.cards.push({ id, x: position.x - origin.x, y: position.y - origin.y, width, height, parent: null, compound: false })
  }
  for (const { id, source, target, bend = 0 } of connections) {
    frames.get(cardById.get(target)?.parent ?? null)?.connections.push({ id, source, target, bend })
  }
  return [...frames.values()].filter((frame) => frame.connections.length > 0)
}

/** A frame's last routes; `key` stands for the content they were computed for. */
interface RoutedFrame { key: string, routes: ReadonlyMap<string, DrawnRoute> }

/** A frame's routes as far as they arrived and still pass its cards, the rest stepped around them. */
function frameRoutes({ cards, connections }: Frame, routed: RoutedFrame | undefined): Array<[string, Point[]]> {
  const cardById = new Map(cards.map((card) => [card.id, card]))
  return connections.flatMap((connection) => {
    const source = cardById.get(connection.source)
    const target = cardById.get(connection.target)
    if (!source || !target) return []
    const arrived = currentRoute(routed?.routes.get(connection.id), connection, cardById)
    const points = arrived && isClearOfCards(arrived, cards) ? arrived : steppedRoute(source, target, cards)
    return [[connection.id, points]]
  })
}

/**
 * Routes for connections from left to right between cards of the same frame, by connection id in absolute coordinates.
 *
 * - An open frame is an obstacle like any card for its siblings; its contents are routed apart
 * - Routes are kept relative to their frame, so a frame that moves as a whole is not routed again
 * - `framePadding`: the free space above and below a frame's contents, which its routes may use but not leave
 * - Connections to one card end in a shared trunk that branches to their sources
 * - Until a route past the cards arrives, a connection steps around them
 */
export function useFrameRoutes(cards: readonly NestableCard[], connections: readonly DiagramConnection[], framePadding: number): Routes {
  const isRouterReady = useRouterReady()
  const queue = useRoutingQueue("settled")
  const [routedFrames, setRoutedFrames] = useState<ReadonlyMap<string | null, RoutedFrame>>(new Map())
  const frames = useMemo(() => connectedFrames(cards, connections).map((frame) => ({
    ...frame, key: JSON.stringify([frame.id, framePadding, frame.cards, frame.connections]),
  })), [cards, connections, framePadding])

  const frameKeysRef = useRef(new Set<string>())
  useEffect(() => {
    frameKeysRef.current = new Set(frames.map(({ key }) => key))
    if (!isRouterReady) return
    const changedFrames = frames.filter(({ id, key }) => routedFrames.get(id)?.key !== key)
    queue.replaceWaiting(changedFrames.map(({ id, key, cards: frameCards, connections: frameConnections }) => {
      const walls = frameWalls(frameCards, frameConnections, id === null ? null : framePadding)
      return {
        key,
        input: { cards: [...frameCards, ...walls], edges: frameConnections, style: RIGHTWARD_ROUTING },
        onRoutes: (routes) => {
          if (!frameKeysRef.current.has(key)) return
          // A failed routing counts as done too, else it is tried again forever
          const routed = { key, routes: drawnRoutes(routes ?? new Map(), frameCards, frameConnections, false) }
          setRoutedFrames((current) => new Map([...current, [id, routed]]))
        },
      }
    }))
  }, [isRouterReady, frames, routedFrames, framePadding, queue])

  return useMemo(() => new Map(frames.flatMap((frame) => {
    const { origin } = frame
    return frameRoutes(frame, routedFrames.get(frame.id)).map(([id, points]) =>
      [id, points.map(({ x, y }) => ({ x: x + origin.x, y: y + origin.y }))] as const)
  })), [frames, routedFrames])
}
