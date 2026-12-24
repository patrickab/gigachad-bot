// Cards nested in cards, for every diagram drawn with React Flow: a diagram's own
// graph keeps absolute positions, React Flow wants each child relative to its
// parent. Converts both ways and merges a rebuilt node list into the live one.
// The absolute cards feed lib/domain/edgeRouting through useConnectionRoutes.
import type { Node } from "@xyflow/react"
import type { Point, RouteCard } from "@/lib/domain/edgeRouting"

/** The size of a card React Flow has not measured yet, and of a card's first render. */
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

/** The part of a React Flow node that follows from where its card lies. */
export interface NodePlacement {
  id: string
  position: Point
  parentId?: string
  style: { width: number, height: number }
}

/** A React Flow node whose data says whether it frames other cards, which connections may cross. */
export type RoutableNode = Node<{ compound: boolean }>

/** React Flow nodes for the cards, parents before their children; `contentOf` gives what placement does not decide, such as `type` and `data`. */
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

// Live flow nodes as cards in absolute coordinates, so routing works across nesting levels mid-drag.
// A node React Flow has not measured yet counts at FALLBACK_SIZE.
export function routeCards(nodes: readonly RoutableNode[]): RouteCard[] {
  const byId = new Map(nodes.map((node) => [node.id, node]))
  const absolute = (node: RoutableNode): Point => {
    const parent = node.parentId ? byId.get(node.parentId) : undefined
    if (!parent) return node.position
    const origin = absolute(parent)
    return { x: origin.x + node.position.x, y: origin.y + node.position.y }
  }
  return nodes.map((node) => ({
    id: node.id, ...absolute(node),
    width: node.measured?.width ?? FALLBACK_SIZE.width, height: node.measured?.height ?? FALLBACK_SIZE.height,
    parent: node.parentId ?? null, compound: node.data.compound,
  }))
}

// Fields React Flow owns on a node/edge; the graph never describes them.
const RETAINED_BY_FLOW = ["selected", "measured", "dragging"] as const

// Rebuild flow items from the graph, carrying over only what React Flow owns. A
// blind replace clears selection and drops measurements on every edit, making
// edges jump and handles fade mid-interaction. Merging the other way round is
// just as wrong: it would keep keys the rebuilt item deliberately omits, e.g. a
// stale `parentId` after a node is dropped out of its frame.
export function reconcile<T extends { id: string }>(current: T[], next: T[]): T[] {
  const previous = new Map(current.map((item) => [item.id, item as Record<string, unknown>]))
  return next.map((item) => {
    const existing = previous.get(item.id)
    if (!existing) return item
    // An update landing mid-drag must not yank the node back to its stored position.
    if (existing.dragging) return existing as T
    const merged: Record<string, unknown> = { ...item }
    for (const key of RETAINED_BY_FLOW) if (key in existing) merged[key] = existing[key]
    return merged as T
  })
}
