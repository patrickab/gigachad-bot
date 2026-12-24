# `src/frontend/features/editor/architecture/architectureFlow.ts`

Turns the architecture graph into the node and edge form the React Flow library draws, and holds the editor's grid.

Consumes:
- The editor's graph with absolute positions
- The shared nesting of components/diagram, which orders the nodes and makes child positions relative

Provides:
- Flow nodes and edges whose data carries the graph item and the card's callbacks
- Grid snapping, so saved positions do not drift by fractions of a pixel

Facts:
- A position in a card's patch is relative to the parent node, unlike every position in the graph

## Directory

- [`src/frontend/features/editor/architecture/`](../architecture.md)

## Imports

- [`src/frontend/components/diagram/nestedNodes.ts`](../../../components/diagram/nestedNodes.ts.md)
- [`src/frontend/features/editor/architecture/diagramGraph.ts`](diagramGraph.ts.md)

## Imported by

- [`src/frontend/features/editor/architecture/ArchitectureDiagramSurface.tsx`](ArchitectureDiagramSurface.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureEdge.tsx`](ArchitectureEdge.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureNodeCard.tsx`](ArchitectureNodeCard.tsx.md)
- [`src/frontend/features/editor/architecture/graphEdits.ts`](graphEdits.ts.md)
- [`src/frontend/features/editor/architecture/useCardFit.ts`](useCardFit.ts.md)
- [`src/frontend/features/editor/architecture/useCardText.ts`](useCardText.ts.md)
- [`src/frontend/features/editor/architecture/useEdgeGeometry.ts`](useEdgeGeometry.ts.md)
- [`src/frontend/features/editor/architecture/useNodeClipboard.ts`](useNodeClipboard.ts.md)
- [`src/frontend/features/editor/architecture/useSurfaceDrawing.ts`](useSurfaceDrawing.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`GraphFlowNode`](#interface-GraphFlowNode) | type | ×4 | ×7 |  | `src/frontend/features/editor/architecture/architectureFlow.ts:32` |
| [`GraphFlowEdge`](#interface-GraphFlowEdge) | type | ×3 | ×5 |  | `src/frontend/features/editor/architecture/architectureFlow.ts:33` |
| [`GraphFlowInstance`](#interface-GraphFlowInstance) | type | ×3 | ×3 |  | `src/frontend/features/editor/architecture/architectureFlow.ts:34` |
| [`ArchitectureNodeData`](#interface-ArchitectureNodeData) | interface | ×2 | ×2 |  | `src/frontend/features/editor/architecture/architectureFlow.ts:22-30` |
| [`GRID_SIZE`](#interface-GRID_SIZE) | constant | ×2 | ×6 | Drag/resize commits round to this grid, so autosaved positions stay stable pixel values instead of accumulating… | `src/frontend/features/editor/architecture/architectureFlow.ts:11` |
| [`NODE_MIN_HEIGHT`](#interface-NODE_MIN_HEIGHT) | constant | ×2 | ×3 |  | `src/frontend/features/editor/architecture/architectureFlow.ts:7` |
| [`NodePatch`](#interface-NodePatch) | type | ×2 | ×2 | What a card may change about its node; a position is relative to the node's parent. | `src/frontend/features/editor/architecture/architectureFlow.ts:20` |
| [`snapToGrid`](#interface-snapToGrid) | constant | ×2 | ×8 |  | `src/frontend/features/editor/architecture/architectureFlow.ts:12` |
| [`NodeRemoval`](#interface-NodeRemoval) | interface | ×1 | ×1 |  | `src/frontend/features/editor/architecture/architectureFlow.ts:14-17` |
| [`toFlowEdges`](#interface-toFlowEdges) | function | ×1 | ×2 |  | `src/frontend/features/editor/architecture/architectureFlow.ts:43-45` |
| [`toFlowNodes`](#interface-toFlowNodes) | function | ×1 | ×1 |  | `src/frontend/features/editor/architecture/architectureFlow.ts:36-41` |

<a id="interface-GraphFlowNode"></a>

**`GraphFlowNode`** · `src/frontend/features/editor/architecture/architectureFlow.ts:32` · type · ×4 files · ×7 uses

```ts
export type GraphFlowNode
```

<a id="interface-GraphFlowEdge"></a>

**`GraphFlowEdge`** · `src/frontend/features/editor/architecture/architectureFlow.ts:33` · type · ×3 files · ×5 uses

```ts
export type GraphFlowEdge
```

<a id="interface-GraphFlowInstance"></a>

**`GraphFlowInstance`** · `src/frontend/features/editor/architecture/architectureFlow.ts:34` · type · ×3 files · ×3 uses

```ts
export type GraphFlowInstance
```

<a id="interface-ArchitectureNodeData"></a>

**`ArchitectureNodeData`** · `src/frontend/features/editor/architecture/architectureFlow.ts:22-30` · interface · ×2 files · ×2 uses

```ts
export interface ArchitectureNodeData extends DiagramNode, Record<string, unknown>
```

<a id="interface-GRID_SIZE"></a>

**`GRID_SIZE`** · `src/frontend/features/editor/architecture/architectureFlow.ts:11` · constant · ×2 files · ×6 uses

```ts
export const GRID_SIZE
```

Drag/resize commits round to this grid, so autosaved positions stay stable
pixel values instead of accumulating sub-pixel drift across edit sessions.

<a id="interface-NODE_MIN_HEIGHT"></a>

**`NODE_MIN_HEIGHT`** · `src/frontend/features/editor/architecture/architectureFlow.ts:7` · constant · ×2 files · ×3 uses

```ts
export const NODE_MIN_HEIGHT
```

<a id="interface-NodePatch"></a>

**`NodePatch`** · `src/frontend/features/editor/architecture/architectureFlow.ts:20` · type · ×2 files · ×2 uses

```ts
export type NodePatch
```

What a card may change about its node; a position is relative to the node's parent.

<a id="interface-snapToGrid"></a>

**`snapToGrid`** · `src/frontend/features/editor/architecture/architectureFlow.ts:12` · constant · ×2 files · ×8 uses

```ts
export const snapToGrid
```

<a id="interface-NodeRemoval"></a>

**`NodeRemoval`** · `src/frontend/features/editor/architecture/architectureFlow.ts:14-17` · interface · ×1 files · ×1 uses

```ts
export interface NodeRemoval
```

<a id="interface-toFlowEdges"></a>

**`toFlowEdges`** · `src/frontend/features/editor/architecture/architectureFlow.ts:43-45` · function · ×1 files · ×2 uses

```ts
export function toFlowEdges(edges: DiagramEdge[]): GraphFlowEdge[]
```

<a id="interface-toFlowNodes"></a>

**`toFlowNodes`** · `src/frontend/features/editor/architecture/architectureFlow.ts:36-41` · function · ×1 files · ×1 uses

```ts
export function toFlowNodes(nodes: DiagramNode[], onNodeChange: ArchitectureNodeData["onChange"], kinds: readonly string[], claimAutoEdit?: ArchitectureNodeData["claimAutoEdit"], remove?: NodeRemoval): GraphFlowNode[]
```
