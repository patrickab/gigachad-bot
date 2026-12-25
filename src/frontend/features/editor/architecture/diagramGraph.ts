// The graph the architecture surface draws, and the adapter between it and LikeC4:
// a parsed view becomes a graph, and an edited graph becomes operations for the C4 service.
import type { ArchitectureOperation, ArchitectureView } from "@/lib/domain/architecture"

export interface DiagramNode {
  /** Element FQN, or a DRAFT_PREFIX id for a drawn node that has no title yet. */
  id: string
  title: string
  /** The element description, one line per bullet. */
  bullets: string[]
  kind: string
  /** Enclosing node in this view (a compound), not necessarily the element's model parent. */
  parent: string | null
  compound: boolean
  /** Absolute flow coordinates, also for nested nodes. */
  position: { x: number, y: number }
  width: number
  height: number
}

export interface DiagramEdge {
  id: string
  source: string
  target: string
  label?: string
  /** Empty for a connection drawn but not yet in the model. */
  relations: string[]
  path?: { bend: number }
}

export interface DiagramGraph {
  nodes: DiagramNode[]
  edges: DiagramEdge[]
}

/** LikeC4 ids cannot contain `~`, so a draft id never collides with an element. */
const DRAFT_PREFIX = "~draft-"
export const isDraft = (id: string) => id.startsWith(DRAFT_PREFIX)
/** A titled draft: the write that creates its element is under way, so `diffGraph` writes no further change to it. */
export const isBeingCreated = ({ id, title }: Pick<DiagramNode, "id" | "title">) => isDraft(id) && title.trim() !== ""

export function nextDraftId(taken: Iterable<string>): string {
  const used = new Set(taken)
  let index = 1
  while (used.has(`${DRAFT_PREFIX}${index}`)) index += 1
  return `${DRAFT_PREFIX}${index}`
}

/** The view as the surface draws it; LikeC4 already applied the saved positions. */
export function graphFromView(view: ArchitectureView): DiagramGraph {
  return {
    nodes: view.nodes.map((node) => ({
      id: node.id,
      title: node.title,
      bullets: node.description.split("\n").map((line) => line.trim()).filter(Boolean),
      kind: node.kind,
      parent: node.parent,
      compound: node.compound,
      position: { x: node.x, y: node.y },
      width: node.width,
      height: node.height,
    })),
    edges: view.edges.map((edge) => ({
      id: edge.id,
      source: edge.source,
      target: edge.target,
      ...(edge.label ? { label: edge.label } : {}),
      relations: edge.relations,
      ...(edge.bend !== null ? { path: { bend: edge.bend } } : {}),
    })),
  }
}

/** Room a parent keeps around its children, and above them for its own title (as the C4 service's layout does). */
const FRAME_PADDING = 32
const FRAME_TITLE = 64
/**
 * Grows each frame on the sides where a child lies outside it, innermost first.
 * Every other node is drawn as saved, and comes back as the same object.
 */
export function growFrames(nodes: DiagramNode[]): DiagramNode[] {
  const grow = (node: DiagramNode): DiagramNode => {
    const own = edgesOf(node)
    const children = nodes.filter((child) => child.parent === node.id).map((child) => edgesOf(grow(child)))
    const left = Math.min(own.left, ...children.filter((child) => child.left < own.left).map((child) => child.left - FRAME_PADDING))
    const top = Math.min(own.top, ...children.filter((child) => child.top < own.top).map((child) => child.top - FRAME_TITLE))
    const right = Math.max(own.right, ...children.filter((child) => child.right > own.right).map((child) => child.right + FRAME_PADDING))
    const bottom = Math.max(own.bottom, ...children.filter((child) => child.bottom > own.bottom).map((child) => child.bottom + FRAME_PADDING))
    const holdsItsChildren = left === own.left && top === own.top && right === own.right && bottom === own.bottom
    return holdsItsChildren ? node : { ...node, position: { x: left, y: top }, width: right - left, height: bottom - top }
  }
  return nodes.map(grow)
}

const edgesOf = ({ position, width, height }: DiagramNode) => ({ left: position.x, top: position.y, right: position.x + width, bottom: position.y + height })

interface GraphChange {
  /** Model, view, and layout operations, in the order to apply them. */
  ops: ArchitectureOperation[]
  /** Untitled drawn nodes: kept locally until a title makes them an element. */
  drafts: DiagramNode[]
  /** A change the model cannot express; shown instead of applied. */
  rejected: string | null
}

const rectOf = (node: DiagramNode) => ({ x: node.position.x, y: node.position.y, width: node.width, height: node.height })

/**
 * Turns one surface edit into operations. A delete names only the nodes and
 * connections the surface removed, and the C4 service takes every other use of
 * them along. A node drawn outside every element goes into the view's scope;
 * the server knows which.
 */
export function diffGraph(before: DiagramGraph, after: DiagramGraph, view: string, kinds: readonly string[]): GraphChange {
  const ops: ArchitectureOperation[] = []
  const layout: Extract<ArchitectureOperation, { op: "layout" }> = { op: "layout", view, nodes: {}, edges: {} }
  const drafts: DiagramNode[] = []
  const previous = new Map(before.nodes.map((node) => [node.id, node]))
  const next = new Set(after.nodes.map((node) => node.id))
  const refuse = (reason: string): GraphChange => ({ ops: [], drafts: before.nodes.filter((node) => isDraft(node.id)), rejected: reason })

  for (const node of after.nodes) {
    const title = node.title.trim()
    if (isDraft(node.id)) {
      if (!title) { drafts.push(node); continue }
      const old = previous.get(node.id)
      if (old && isBeingCreated(old)) continue
      ops.push({
        // Drawn nodes are components unless chosen otherwise; systems and containers come from the tree.
        op: "addElement", parent: node.parent, kind: node.kind || (kinds.includes("component") ? "component" : kinds[0] ?? "component"), title,
        ...(node.bullets.length > 0 ? { description: node.bullets.join("\n") } : {}),
        layout: { view, ...rectOf(node) },
      })
      continue
    }
    const old = previous.get(node.id)
    if (!old) continue
    if (title && title !== old.title) ops.push({ op: "setTitle", element: node.id, title })
    if (node.bullets.join("\n") !== old.bullets.join("\n")) ops.push({ op: "setDescription", element: node.id, description: node.bullets.join("\n") })
    if (node.kind !== old.kind) ops.push({ op: "setKind", element: node.id, kind: node.kind })
    const moved = node.position.x !== old.position.x || node.position.y !== old.position.y || node.width !== old.width || node.height !== old.height
    if (node.parent !== old.parent) {
      ops.push({ op: "reparent", element: node.id, parent: node.parent })
      // Reparenting keeps the name, so the new FQN is known before the server answers.
      const name = node.id.slice(node.id.lastIndexOf(".") + 1)
      layout.nodes[node.parent ? `${node.parent}.${name}` : name] = rectOf(node)
    } else if (moved) layout.nodes[node.id] = rectOf(node)
  }

  const removedElements = before.nodes.filter((node) => !next.has(node.id) && !isDraft(node.id)).map((node) => node.id)
  const previousEdges = new Map(before.edges.map((edge) => [edge.id, edge]))
  const nextEdges = new Set(after.edges.map((edge) => edge.id))
  const removedRelations = before.edges.filter((edge) => !nextEdges.has(edge.id)).flatMap((edge) => edge.relations)

  for (const edge of after.edges) {
    const old = previousEdges.get(edge.id)
    if (!old) {
      if (isDraft(edge.source) || isDraft(edge.target)) return refuse("Name a new node before connecting it")
      ops.push({ op: "addRelation", source: edge.source, target: edge.target, ...(edge.label ? { label: edge.label } : {}) })
      continue
    }
    if ((edge.label ?? "") !== (old.label ?? "")) {
      if (edge.relations.length !== 1) return refuse(`This connection merges ${edge.relations.length} relationships, edit their labels in Source`)
      ops.push({ op: "setLabel", relation: edge.relations[0], label: edge.label ?? "" })
    }
    if (edge.path?.bend !== old.path?.bend) layout.edges[edge.id] = edge.path ?? null
  }
  if (removedElements.length > 0 || removedRelations.length > 0) {
    ops.push({ op: "delete", elements: removedElements, relations: removedRelations })
  }
  if (Object.keys(layout.nodes).length > 0 || Object.keys(layout.edges).length > 0) ops.push(layout)
  return { ops, drafts, rejected: null }
}
