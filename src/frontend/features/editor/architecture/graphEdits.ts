// Pure edits of the architecture graph, and where a new or dropped node belongs. Positions are absolute unless a type says otherwise.
import type { Point, Rect } from "@/lib/domain/edgeRouting"
import { isDraft, nextDraftId, type DiagramNode } from "./diagramGraph"
import { GRID_SIZE, snapToGrid, type NodePatch } from "./architectureFlow"

export interface DraggedNode {
  id: string
  /** Relative to the node's parent. */
  position: Point
  measured?: { width?: number, height?: number }
}

export function patchNode(nodes: readonly DiagramNode[], id: string, patch: NodePatch): DiagramNode[] {
  const node = nodes.find((candidate) => candidate.id === id)
  const parent = node?.parent ? nodes.find((candidate) => candidate.id === node.parent) : undefined
  const absolute = patch.position && parent
    ? { ...patch, position: { x: patch.position.x + parent.position.x, y: patch.position.y + parent.position.y } }
    : patch
  return nodes.map((candidate) => candidate.id === id ? { ...candidate, ...absolute } : candidate)
}

export function takesNewNode(parent: string | null, topLevelDrawing: boolean): boolean {
  return parent !== null || topLevelDrawing
}

/** The element id of each draft that was saved between two graphs, recognised by its place and size. */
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

/** Copies of the `candidates` as titled drafts, a little below and to the right; frames are left out, as their contents would not come along. */
export function duplicateNodes(candidates: readonly DiagramNode[], occupiedIds: Iterable<string>): DiagramNode[] {
  const taken = new Set(occupiedIds)
  const clones: DiagramNode[] = []
  for (const node of candidates) {
    if (node.compound) continue
    const id = nextDraftId(taken)
    taken.add(id)
    clones.push({ ...node, id, position: { x: snapToGrid(node.position.x + GRID_SIZE * 3), y: snapToGrid(node.position.y + GRID_SIZE * 3) } })
  }
  return clones
}

const holdsPoint = ({ position, width, height }: DiagramNode, { x, y }: Point) =>
  x >= position.x && y >= position.y && x <= position.x + width && y <= position.y + height

/** How deep an element lies in the model, whose ids are dotted paths. */
const modelDepth = (id: string) => id.split(".").length

/** Id of the innermost saved element whose card holds the point. */
export function elementToDrawIn(nodes: readonly DiagramNode[], point: Point): string | null {
  const holders = nodes.filter((node) => !isDraft(node.id) && holdsPoint(node, point)).map((node) => node.id)
  return holders.reduce<string | null>((innermost, id) => innermost === null || modelDepth(id) > modelDepth(innermost) ? id : innermost, null)
}

const frameToDropInto = (nodes: readonly DiagramNode[], point: Point) => elementToDrawIn(nodes.filter((node) => node.compound), point)

/** Room kept between a new card and its neighbours, and the edge of the view. */
const PLACE_GAP = GRID_SIZE * 3

/** Where a new card of that size overlaps no node: as much inside `view` as possible, then as near its middle as possible. */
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

  // On each axis the best place is in the middle, at a neighbour's gap or at the view's edge
  const columns = [middle.x, middle.x - slack.x, middle.x + slack.x, ...blocked.flatMap(({ left, right }) => [left, right])]
  const rows = [middle.y, middle.y - slack.y, middle.y + slack.y, ...blocked.flatMap(({ top, bottom }) => [top, bottom])]
  const places = columns.flatMap((x) => rows.map((y) => ({ x, y }))).filter(isFree)
  const best = places.reduce((nearest, place) =>
    (outsideView(place) - outsideView(nearest) || offMiddle(place) - offMiddle(nearest)) < 0 ? place : nearest)
  return { x: snapToGrid(best.x), y: snapToGrid(best.y) }
}

/** The nodes after a drag: the dragged ones on the grid, nested ones carried along, and a single card dropped into another frame moved into that element. */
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
    const parent = frameToDropInto(nodes, { x: at.x + width / 2, y: at.y + height / 2 })
    if (parent !== lone.parent) reparent = { id: lone.id, parent }
  }
  return nodes.map((node) => {
    const position = placed.get(node.id)
    const shift = position ? undefined : shiftOf(node)
    const next = position ? { ...node, position } : shift ? { ...node, position: { x: node.position.x + shift.x, y: node.position.y + shift.y } } : node
    return reparent?.id === node.id ? { ...next, parent: reparent.parent } : next
  })
}
