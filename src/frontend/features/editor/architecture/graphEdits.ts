// Pure edits the architecture surface applies to its graph, and where a new or
// dropped node belongs, with absolute positions throughout.
import type { Point, Rect } from "@/lib/domain/edgeRouting"
import { isDraft, nextDraftId, type DiagramNode } from "./diagramGraph"
import { GRID_SIZE, snapToGrid, type NodePatch } from "./architectureFlow"

/** A node as React Flow reports it at the end of a drag: positioned relative to its parent. */
export interface DraggedNode {
  id: string
  position: Point
  measured?: { width?: number, height?: number }
}

/** Applies a card's patch, turning its parent-relative position into an absolute one. */
export function patchNode(nodes: readonly DiagramNode[], id: string, patch: NodePatch): DiagramNode[] {
  const node = nodes.find((candidate) => candidate.id === id)
  const parent = node?.parent ? nodes.find((candidate) => candidate.id === node.parent) : undefined
  const absolute = patch.position && parent
    ? { ...patch, position: { x: patch.position.x + parent.position.x, y: patch.position.y + parent.position.y } }
    : patch
  return nodes.map((candidate) => candidate.id === id ? { ...candidate, ...absolute } : candidate)
}

/** Whether a new node may go into `parent`: a view without its own canvas element (a saved view) takes none outside every element. */
export function takesNewNode(parent: string | null, topLevelDrawing: boolean): boolean {
  return parent !== null || topLevelDrawing
}

/** Which element replaced each draft that was saved between two graphs: the new node with the draft's place and size. */
export function savedDraftIds(before: readonly DiagramNode[], after: readonly DiagramNode[]): Map<string, string> {
  const idsBefore = new Set(before.map((node) => node.id))
  const idsAfter = new Set(after.map((node) => node.id))
  const added = after.filter((node) => !idsBefore.has(node.id) && !isDraft(node.id))
  const savedAs = new Map<string, string>()
  for (const draft of before) {
    if (!isDraft(draft.id) || idsAfter.has(draft.id)) continue
    const element = added.find((node) =>
      node.position.x === draft.position.x && node.position.y === draft.position.y && node.width === draft.width && node.height === draft.height)
    if (element) savedAs.set(draft.id, element.id)
  }
  return savedAs
}

/**
 * Clones `candidates` as titled drafts, so each copy becomes a new element,
 * offset diagonally so the copies read as new objects rather than sitting
 * exactly on their sources. Ids avoid `occupied` and each other.
 * Compounds are skipped: copying one would not copy what it contains.
 */
export function duplicateNodes(candidates: readonly DiagramNode[], occupied: Iterable<string>): DiagramNode[] {
  const taken = new Set(occupied)
  const clones: DiagramNode[] = []
  for (const node of candidates) {
    if (node.compound) continue
    const id = nextDraftId(taken)
    taken.add(id)
    clones.push({ ...node, id, position: { x: snapToGrid(node.position.x + GRID_SIZE * 3), y: snapToGrid(node.position.y + GRID_SIZE * 3) } })
  }
  return clones
}

/**
 * The deepest node whose box holds the point: where a drawn or dropped node
 * belongs. Drawing may nest into any element (a leaf then becomes a parent),
 * dropping only into one that already frames others. Ids are element FQNs, so
 * nesting depth is the FQN's length, and `excluded` drops a node's own subtree.
 */
export function innermostNode(nodes: readonly DiagramNode[], x: number, y: number, excluded: ReadonlySet<string>, compoundsOnly: boolean): string | null {
  let best: string | null = null
  for (const node of nodes) {
    if ((compoundsOnly && !node.compound) || isDraft(node.id) || [...excluded].some((id) => node.id === id || node.id.startsWith(`${id}.`))) continue
    if (x < node.position.x || y < node.position.y || x > node.position.x + node.width || y > node.position.y + node.height) continue
    if (best === null || node.id.split(".").length > best.split(".").length) best = node.id
  }
  return best
}

/** Room kept between a new card and its neighbours, and the edge of the view. */
const PLACE_GAP = GRID_SIZE * 3

/**
 * Where a new card of that size overlaps no node: as much inside `view` as possible, then as near its middle as possible.
 * Such a place is in the middle, at a neighbour's gap or at the view's edge on each axis, so only these are tried.
 */
export function freePlace(nodes: readonly DiagramNode[], { width, height }: { width: number, height: number }, view: Rect): Point {
  const middle = { x: view.x + (view.width - width) / 2, y: view.y + (view.height - height) / 2 }
  // How far off the middle the card is still inside the view
  const slack = { x: Math.max(0, (view.width - width) / 2 - PLACE_GAP), y: Math.max(0, (view.height - height) / 2 - PLACE_GAP) }
  const outsideView = ({ x, y }: Point) =>
    Math.hypot(Math.max(0, Math.abs(x - middle.x) - slack.x), Math.max(0, Math.abs(y - middle.y) - slack.y))
  const offMiddle = ({ x, y }: Point) => Math.hypot(x - middle.x, y - middle.y)

  // The positions at which the card would come too close to a node
  const blocked = nodes.map(({ position, width: nodeWidth, height: nodeHeight }) => ({
    left: position.x - PLACE_GAP - width, right: position.x + nodeWidth + PLACE_GAP,
    top: position.y - PLACE_GAP - height, bottom: position.y + nodeHeight + PLACE_GAP,
  }))
  const isFree = ({ x, y }: Point) => !blocked.some(({ left, right, top, bottom }) => x > left && x < right && y > top && y < bottom)

  const columns = [middle.x, middle.x - slack.x, middle.x + slack.x, ...blocked.flatMap(({ left, right }) => [left, right])]
  const rows = [middle.y, middle.y - slack.y, middle.y + slack.y, ...blocked.flatMap(({ top, bottom }) => [top, bottom])]
  const places = columns.flatMap((x) => rows.map((y) => ({ x, y }))).filter(isFree)
  const best = places.reduce((nearest, place) =>
    (outsideView(place) - outsideView(nearest) || offMiddle(place) - offMiddle(nearest)) < 0 ? place : nearest)
  return { x: snapToGrid(best.x), y: snapToGrid(best.y) }
}

/**
 * Snaps every dragged node, carries nested nodes along (React Flow moves them
 * relative to their parent; the graph stores absolute positions), and a
 * single node dropped into a different compound moves into that element.
 */
export function settleDrag(nodes: readonly DiagramNode[], dragged: readonly DraggedNode[]): DiagramNode[] {
  const byId = new Map(nodes.map((node) => [node.id, node]))
  const shifts = new Map<string, Point>()
  const placed = new Map<string, Point>()
  for (const moved of dragged) {
    const node = byId.get(moved.id)
    if (!node) continue
    const origin = node.parent ? byId.get(node.parent)?.position ?? { x: 0, y: 0 } : { x: 0, y: 0 }
    const position = { x: snapToGrid(origin.x + moved.position.x), y: snapToGrid(origin.y + moved.position.y) }
    placed.set(node.id, position)
    shifts.set(node.id, { x: position.x - node.position.x, y: position.y - node.position.y })
  }
  const shiftOf = (node: DiagramNode): Point | undefined => {
    for (let parent = node.parent; parent; parent = byId.get(parent)?.parent ?? null) {
      const shift = shifts.get(parent)
      if (shift) return shift
    }
    return undefined
  }
  let reparent: { id: string, parent: string | null } | null = null
  const [single] = dragged
  const lone = dragged.length === 1 && single ? byId.get(single.id) : undefined
  if (lone && !lone.compound) {
    const at = placed.get(lone.id)!
    const width = single.measured?.width ?? lone.width
    const height = single.measured?.height ?? lone.height
    const parent = innermostNode(nodes, at.x + width / 2, at.y + height / 2, new Set([lone.id]), true)
    if (parent !== lone.parent) reparent = { id: lone.id, parent }
  }
  return nodes.map((node) => {
    const position = placed.get(node.id)
    const shift = position ? undefined : shiftOf(node)
    const next = position ? { ...node, position } : shift ? { ...node, position: { x: node.position.x + shift.x, y: node.position.y + shift.y } } : node
    return reparent?.id === node.id ? { ...next, parent: reparent.parent } : next
  })
}
