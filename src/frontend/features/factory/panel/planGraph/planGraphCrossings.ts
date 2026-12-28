// Cuts plan graph connections at the borders of open cards, as routing joins only cards of one frame, and joins the pieces' routes.

import type { NestableCard } from "@/components/diagram/nestedNodes"
import type { DiagramConnection } from "@/components/diagram/useConnectionRoutes"
import { centre, RIGHTWARD_ROUTING, type Point, type Routes } from "@/lib/domain/edgeRouting"
import type { PlacedCard } from "./planGraphLayout"
import { partingPaths } from "./planGraphModel"

export interface RoutablePieces {
  /** The placed cards and a port on each side of every crossed border. */
  cards: NestableCard[]
  /** Each within one frame. */
  pieces: DiagramConnection[]
  /** From source to target. */
  pieceIdsByConnection: ReadonlyMap<string, string[]>
}

type BorderSide = "left" | "right"
interface Crossing { frame: PlacedCard; side: BorderSide; card: PlacedCard }

// Just large enough for the routing to attach a line
const PORT_SIZE = 1

const crossingId = ({ frame, side, card }: Crossing) => `${side} of ${frame.id} for ${card.id}`
const innerPortId = (crossing: Crossing) => `inside ${crossingId(crossing)}`
const outerPortId = (crossing: Crossing) => `outside ${crossingId(crossing)}`

export function splitAtBorders(cards: readonly PlacedCard[], connections: readonly DiagramConnection[]): RoutablePieces {
  const cardById = new Map(cards.map((card) => [card.id, card]))
  const crossings = new Map<string, Crossing>()
  const pieces = new Map<string, DiagramConnection>()
  const addPiece = (source: string, target: string): string => {
    const id = `${source}->${target}`
    pieces.set(id, { id, source, target })
    return id
  }

  const pieceIdsByConnection = new Map(connections.map((connection) => {
    const { sourcePath, targetPath } = partingPaths(connection, cardById)
    const leaving = bordersAround(sourcePath, "right")
    const entering = bordersAround(targetPath, "left").reverse()
    for (const crossing of [...leaving, ...entering]) crossings.set(crossingId(crossing), crossing)

    const starts = [connection.source, ...leaving.map(outerPortId), ...entering.map(innerPortId)]
    const ends = [...leaving.map(innerPortId), ...entering.map(outerPortId), connection.target]
    return [connection.id, starts.map((start, index) => addPiece(start, ends[index]))]
  }))
  return { cards: [...cards, ...portCards([...crossings.values()])], pieces: [...pieces.values()], pieceIdsByConnection }
}

/** The innermost first. */
function bordersAround(path: readonly PlacedCard[], side: BorderSide): Crossing[] {
  const card = path.at(-1)
  return card === undefined ? [] : path.slice(0, -1).reverse().map((frame) => ({ frame, side, card }))
}

function portCards(crossings: readonly Crossing[]): NestableCard[] {
  const heights = portHeights(crossings)
  return crossings.flatMap((crossing) => {
    const { frame, side } = crossing
    const borderX = side === "left" ? frame.position.x : frame.position.x + frame.width
    const y = heights.get(crossing)! - PORT_SIZE / 2
    const [innerX, outerX] = side === "left" ? [borderX, borderX - PORT_SIZE] : [borderX - PORT_SIZE, borderX]
    const size = { width: PORT_SIZE, height: PORT_SIZE }
    return [
      { id: innerPortId(crossing), parent: frame.id, position: { x: innerX, y }, ...size },
      { id: outerPortId(crossing), parent: frame.parent, position: { x: outerX, y }, ...size },
    ]
  })
}

// Where cards of several columns are level, the one next to the border keeps its middle
function portHeights(crossings: readonly Crossing[]): Map<Crossing, number> {
  const heights = new Map<Crossing, number>()
  const lowestByBorder = new Map<string, number>()
  const middle = ({ card }: Crossing) => centre({ ...card.position, width: card.width, height: card.height }).y
  const distance = ({ frame, side, card }: Crossing) =>
    side === "left" ? card.position.x - frame.position.x : frame.position.x + frame.width - card.position.x - card.width
  for (const crossing of crossings.toSorted((a, b) => middle(a) - middle(b) || distance(a) - distance(b))) {
    const border = `${crossing.side} of ${crossing.frame.id}`
    const lowest = lowestByBorder.get(border) ?? -Infinity
    const height = Math.max(middle(crossing), lowest + RIGHTWARD_ROUTING.nudgeGap)
    heights.set(crossing, height)
    lowestByBorder.set(border, height)
  }
  return heights
}

/** A connection with a piece missing is left out. */
export function joinPieces(pieceIdsByConnection: RoutablePieces["pieceIdsByConnection"], pieceRoutes: Routes): Routes {
  const routes = new Map<string, Point[]>()
  for (const [id, pieceIds] of pieceIdsByConnection) {
    const parts = pieceIds.map((pieceId) => pieceRoutes.get(pieceId) ?? [])
    if (parts.every((part) => part.length > 0)) routes.set(id, parts.reduce(joinedAtPort))
  }
  return routes
}

// Pieces meet level at a port, so dropping both end points leaves no corner
const joinedAtPort = (before: Point[], after: Point[]): Point[] => [...before.slice(0, -1), ...after.slice(1)]
