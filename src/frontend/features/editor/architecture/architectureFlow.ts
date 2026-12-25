// The React Flow side of the architecture surface: node and edge shapes, the
// saved grid, and the graph as React Flow items; components/diagram does the nesting.
import type { Edge, Node, ReactFlowInstance } from "@xyflow/react"
import type { DiagramEdge, DiagramNode } from "@/features/editor/architecture/diagramGraph"
import { nestCards } from "@/components/diagram/nestedNodes"

/** The narrowest card a user can draw or resize one to; the text wraps inside it. */
export const NODE_MIN_WIDTH = 80
export const NODE_MIN_HEIGHT = 48

// Drag/resize commits round to this grid, so autosaved positions stay stable
// pixel values instead of accumulating sub-pixel drift across edit sessions.
export const GRID_SIZE = 8
export const snapToGrid = (value: number) => Math.round(value / GRID_SIZE) * GRID_SIZE

export interface NodeRemoval {
  label: string
  run: (ids: string[], edges?: DiagramEdge[]) => void
}

/** What a card may change about its node; a position is relative to the node's parent. */
export type NodePatch = Partial<Pick<DiagramNode, "title" | "bullets" | "kind" | "width" | "height" | "position">>

export interface ArchitectureNodeData extends DiagramNode, Record<string, unknown> {
  /** Absent when read-only: the card then shows its text plainly and takes no input. */
  onChange?: (id: string, patch: NodePatch) => void
  /** Kinds a selected node may switch to; empty when it cannot. */
  kinds: readonly string[]
  /** True exactly once, for the node the user just created. */
  claimAutoEdit?: (id: string) => boolean
  /** The corner X: what it says and does; absent when read-only. */
  remove?: NodeRemoval
}

export type GraphFlowNode = Node<ArchitectureNodeData, "architecture-node">
export type GraphFlowEdge = Edge<DiagramEdge & Record<string, unknown>, "architecture-edge">
export type GraphFlowInstance = ReactFlowInstance<GraphFlowNode, GraphFlowEdge>

export function toFlowNodes(nodes: DiagramNode[], onNodeChange: ArchitectureNodeData["onChange"], kinds: readonly string[], claimAutoEdit?: ArchitectureNodeData["claimAutoEdit"], remove?: NodeRemoval): GraphFlowNode[] {
  return nestCards(nodes, (node) => ({
    type: "architecture-node" as const,
    data: { ...node, onChange: onNodeChange, kinds, claimAutoEdit, remove },
  }))
}

export function toFlowEdges(edges: DiagramEdge[]): GraphFlowEdge[] {
  return edges.map((edge) => ({ id: edge.id, source: edge.source, target: edge.target, type: "architecture-edge", data: { ...edge } }))
}
