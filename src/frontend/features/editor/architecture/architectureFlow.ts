// The architecture graph as React Flow nodes and edges, and the grid saved positions lie on.
import type { Edge, Node, ReactFlowInstance } from "@xyflow/react"
import type { DiagramEdge, DiagramNode } from "@/features/editor/architecture/diagramGraph"
import { nestCards } from "@/components/diagram/nestedNodes"

export const NODE_MIN_WIDTH = 80
export const NODE_MIN_HEIGHT = 48

export const GRID_SIZE = 8
export const snapToGrid = (value: number) => Math.round(value / GRID_SIZE) * GRID_SIZE

export interface NodeRemoval {
  label: string
  /** `edges`, when given, are the connections that remain, written in the same change. */
  run: (ids: string[], edges?: DiagramEdge[]) => void
}

/** A card's change of its node; a position is relative to the node's parent. */
export type NodePatch = Partial<Pick<DiagramNode, "title" | "bullets" | "kind" | "width" | "height" | "position">>

export interface ArchitectureNodeData extends DiagramNode, Record<string, unknown> {
  /** Absent when read-only. */
  onChange?: (id: string, patch: NodePatch) => void
  /** Kinds a selected node may switch to; empty when it cannot. */
  kinds: readonly string[]
  /** True exactly once, for the node the user just created. */
  claimAutoEdit?: (id: string) => boolean
  /** Absent when read-only. */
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
