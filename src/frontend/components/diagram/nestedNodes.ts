// Cards nested in cards: converts between a graph's absolute positions and React Flow's, which are relative to the parent,
// and merges a rebuilt node list into the live one.
import type { Node } from "@xyflow/react"
import type { Point, RouteCard } from "@/lib/domain/edgeRouting"

/** The size of a card not measured yet. */
export const FALLBACK_SIZE = { width: 224, height: 96 }

export interface NestableCard {
  id: string
  /** The enclosing card; an id that is not among the cards counts as none. */
  parent?: string | null
  /** Absolute flow coordinates, also for nested cards. */
  position: Point
  width: number
  height: number
}

export interface NodePlacement {
  id: string
  position: Point
  parentId?: string
  style: { width: number, height: number }
}

/** `compound`: frames other cards, so connections may cross it. */
export type RoutableNode = Node<{ compound: boolean }>

/** React Flow nodes for the cards, parents before their children; `contentOf` gives the rest, such as `type` and `data`. */
export function nestCards<Card extends NestableCard, Content extends object>(cards: readonly Card[], contentOf: (card: Card) => Content): Array<Content & NodePlacement> {
  const byId = new Map(cards.map((card) => [card.id, card]))
  const parentOf = (card: Card) => card.parent ? byId.get(card.parent) : undefined
  const depth = (card: Card): number => {
    const parent = parentOf(card)
    return parent ? 1 + depth(parent) : 0
  }
  return [...cards].sort((a, b) => depth(a) - depth(b)).map((card) => {
    const parent = parentOf(card)
    return {
      ...contentOf(card),
      id: card.id,
      position: parent ? { x: card.position.x - parent.position.x, y: card.position.y - parent.position.y } : card.position,
      ...(parent ? { parentId: parent.id } : {}),
      style: { width: card.width, height: card.height },
    }
  })
}

/** Looks up the absolute position of a flow node among `nodes`; a parent that is not among them counts as none. */
export function absolutePositions(nodes: readonly Node[]): (node: Node) => Point {
  const byId = new Map(nodes.map((node) => [node.id, node]))
  const absolute = (node: Node): Point => {
    const parent = node.parentId ? byId.get(node.parentId) : undefined
    if (!parent) return node.position
    const origin = absolute(parent)
    return { x: origin.x + node.position.x, y: origin.y + node.position.y }
  }
  return absolute
}

/** Live flow nodes as cards in absolute coordinates. */
export function routeCards(nodes: readonly RoutableNode[]): RouteCard[] {
  const positionOf = absolutePositions(nodes)
  return nodes.map((node) => ({
    id: node.id, ...positionOf(node),
    width: node.measured?.width ?? FALLBACK_SIZE.width, height: node.measured?.height ?? FALLBACK_SIZE.height,
    parent: node.parentId ?? null, compound: node.data.compound,
  }))
}

/** What React Flow keeps on a node or edge and the graph does not describe. */
const RETAINED_BY_FLOW = ["selected", "measured", "dragging"] as const

/** The `next` items with the selection, measurements and drags of the `current` ones; an item being dragged stays as it is. */
export function reconcile<T extends { id: string }>(current: T[], next: T[]): T[] {
  const previous = new Map(current.map((item) => [item.id, item as Record<string, unknown>]))
  return next.map((item) => {
    const existing = previous.get(item.id)
    if (!existing) return item
    if (existing.dragging) return existing as T
    // Not the other way round: a key the next item omits, such as `parentId`, has to go
    const merged: Record<string, unknown> = { ...item }
    for (const key of RETAINED_BY_FLOW) if (key in existing) merged[key] = existing[key]
    return merged as T
  })
}
