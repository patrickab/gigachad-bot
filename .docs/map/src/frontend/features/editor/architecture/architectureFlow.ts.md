# `src/frontend/features/editor/architecture/architectureFlow.ts`

Converts between the architecture graph and the node and edge form the React Flow library draws.

The graph stores absolute positions, while React Flow positions a nested node relative to its parent. This file is the one place that knows both forms, and it also holds the grid and fallback sizes the editor shares.

Consumes:
- The editor's graph with absolute positions
- Live React Flow nodes, with measured sizes once they exist

Provides:
- Flow nodes and edges built from the graph, and card rectangles in absolute coordinates for routing
- A merge of a rebuilt graph into the live items that keeps selection and measurements
- Grid snapping, so saved positions do not drift by fractions of a pixel

Invariants:
- Parents come before their children in the node list, as React Flow requires
- The merge starts from the rebuilt item and copies only the fields React Flow owns; the other way round would keep stale keys such as an old parent
- A node being dragged keeps its live state, so an update landing mid-drag does not move it back

Facts:
- A position in a card's patch is relative to the parent node, unlike every position in the graph

## Directory

- [`src/frontend/features/editor/architecture/`](../architecture.md)

## Imports

- [`src/frontend/features/editor/architecture/diagramGraph.ts`](diagramGraph.ts.md)
- [`src/frontend/lib/domain/edgeRouting.ts`](../../../lib/domain/edgeRouting.ts.md)

## Imported by

- [`src/frontend/features/editor/architecture/ArchitectureDiagramSurface.tsx`](ArchitectureDiagramSurface.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureEdge.tsx`](ArchitectureEdge.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureNodeCard.tsx`](ArchitectureNodeCard.tsx.md)
- [`src/frontend/features/editor/architecture/graphEdits.ts`](graphEdits.ts.md)
- [`src/frontend/features/editor/architecture/useCardFit.ts`](useCardFit.ts.md)
- [`src/frontend/features/editor/architecture/useCardText.ts`](useCardText.ts.md)
- [`src/frontend/features/editor/architecture/useEdgeGeometry.ts`](useEdgeGeometry.ts.md)
- [`src/frontend/features/editor/architecture/useNodeClipboard.ts`](useNodeClipboard.ts.md)
- [`src/frontend/features/editor/architecture/useSurfaceCamera.ts`](useSurfaceCamera.ts.md)
- [`src/frontend/features/editor/architecture/useSurfaceDrawing.ts`](useSurfaceDrawing.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`GraphFlowNode`](#interface-GraphFlowNode) | type | ×5 | ×10 |  | `src/frontend/features/editor/architecture/architectureFlow.ts:34` |
| [`GraphFlowInstance`](#interface-GraphFlowInstance) | type | ×4 | ×4 |  | `src/frontend/features/editor/architecture/architectureFlow.ts:36` |
| [`GraphFlowEdge`](#interface-GraphFlowEdge) | type | ×3 | ×5 |  | `src/frontend/features/editor/architecture/architectureFlow.ts:35` |
| [`ArchitectureNodeData`](#interface-ArchitectureNodeData) | interface | ×2 | ×2 |  | `src/frontend/features/editor/architecture/architectureFlow.ts:24-32` |
| [`GRID_SIZE`](#interface-GRID_SIZE) | constant | ×2 | ×6 | Drag/resize commits round to this grid, so autosaved positions stay stable pixel values instead of accumulating… | `src/frontend/features/editor/architecture/architectureFlow.ts:13` |
| [`NODE_MIN_HEIGHT`](#interface-NODE_MIN_HEIGHT) | constant | ×2 | ×3 |  | `src/frontend/features/editor/architecture/architectureFlow.ts:9` |
| [`NodePatch`](#interface-NodePatch) | type | ×2 | ×2 | What a card may change about its node; a position is relative to the node's parent. | `src/frontend/features/editor/architecture/architectureFlow.ts:22` |
| [`snapToGrid`](#interface-snapToGrid) | constant | ×2 | ×8 |  | `src/frontend/features/editor/architecture/architectureFlow.ts:14` |
| [`FALLBACK_SIZE`](#interface-FALLBACK_SIZE) | constant | ×1 | ×1 | The size of a card React Flow has not measured yet, and of a card's first render. | `src/frontend/features/editor/architecture/architectureFlow.ts:8` |
| [`NodeRemoval`](#interface-NodeRemoval) | interface | ×1 | ×1 |  | `src/frontend/features/editor/architecture/architectureFlow.ts:16-19` |
| [`reconcile`](#interface-reconcile) | function | ×1 | ×2 | Rebuild flow items from the graph, carrying over only what React Flow owns. A blind replace clears selection and drops… | `src/frontend/features/editor/architecture/architectureFlow.ts:87-98` |
| [`routeCards`](#interface-routeCards) | function | ×1 | ×1 | Live flow nodes as cards in absolute coordinates, so routing works across nesting levels mid-drag. A node React Flow… | `src/frontend/features/editor/architecture/architectureFlow.ts:64-77` |
| [`toFlowEdges`](#interface-toFlowEdges) | function | ×1 | ×2 |  | `src/frontend/features/editor/architecture/architectureFlow.ts:58-60` |
| [`toFlowNodes`](#interface-toFlowNodes) | function | ×1 | ×1 | React Flow wants a parent before its children, and each child positioned relative to its parent; the graph keeps… | `src/frontend/features/editor/architecture/architectureFlow.ts:40-56` |

<a id="interface-GraphFlowNode"></a>

**`GraphFlowNode`** · `src/frontend/features/editor/architecture/architectureFlow.ts:34` · type · ×5 files · ×10 uses

```ts
export type GraphFlowNode
```

<a id="interface-GraphFlowInstance"></a>

**`GraphFlowInstance`** · `src/frontend/features/editor/architecture/architectureFlow.ts:36` · type · ×4 files · ×4 uses

```ts
export type GraphFlowInstance
```

<a id="interface-GraphFlowEdge"></a>

**`GraphFlowEdge`** · `src/frontend/features/editor/architecture/architectureFlow.ts:35` · type · ×3 files · ×5 uses

```ts
export type GraphFlowEdge
```

<a id="interface-ArchitectureNodeData"></a>

**`ArchitectureNodeData`** · `src/frontend/features/editor/architecture/architectureFlow.ts:24-32` · interface · ×2 files · ×2 uses

```ts
export interface ArchitectureNodeData extends DiagramNode, Record<string, unknown>
```

<a id="interface-GRID_SIZE"></a>

**`GRID_SIZE`** · `src/frontend/features/editor/architecture/architectureFlow.ts:13` · constant · ×2 files · ×6 uses

```ts
export const GRID_SIZE
```

Drag/resize commits round to this grid, so autosaved positions stay stable
pixel values instead of accumulating sub-pixel drift across edit sessions.

<a id="interface-NODE_MIN_HEIGHT"></a>

**`NODE_MIN_HEIGHT`** · `src/frontend/features/editor/architecture/architectureFlow.ts:9` · constant · ×2 files · ×3 uses

```ts
export const NODE_MIN_HEIGHT
```

<a id="interface-NodePatch"></a>

**`NodePatch`** · `src/frontend/features/editor/architecture/architectureFlow.ts:22` · type · ×2 files · ×2 uses

```ts
export type NodePatch
```

What a card may change about its node; a position is relative to the node's parent.

<a id="interface-snapToGrid"></a>

**`snapToGrid`** · `src/frontend/features/editor/architecture/architectureFlow.ts:14` · constant · ×2 files · ×8 uses

```ts
export const snapToGrid
```

<a id="interface-FALLBACK_SIZE"></a>

**`FALLBACK_SIZE`** · `src/frontend/features/editor/architecture/architectureFlow.ts:8` · constant · ×1 files · ×1 uses

```ts
export const FALLBACK_SIZE
```

The size of a card React Flow has not measured yet, and of a card's first render.

<a id="interface-NodeRemoval"></a>

**`NodeRemoval`** · `src/frontend/features/editor/architecture/architectureFlow.ts:16-19` · interface · ×1 files · ×1 uses

```ts
export interface NodeRemoval
```

<a id="interface-reconcile"></a>

**`reconcile`** · `src/frontend/features/editor/architecture/architectureFlow.ts:87-98` · function · ×1 files · ×2 uses

```ts
export function reconcile<T extends { id: string }>(current: T[], next: T[]): T[]
```

Rebuild flow items from the graph, carrying over only what React Flow owns. A
blind replace clears selection and drops measurements on every edit, making
edges jump and handles fade mid-interaction. Merging the other way round is
just as wrong: it would keep keys the rebuilt item deliberately omits, e.g. a
stale `parentId` after a node is dropped out of its frame.

<a id="interface-routeCards"></a>

**`routeCards`** · `src/frontend/features/editor/architecture/architectureFlow.ts:64-77` · function · ×1 files · ×1 uses

```ts
export function routeCards(nodes: readonly GraphFlowNode[]): RouteCard[]
```

Live flow nodes as cards in absolute coordinates, so routing works across nesting levels mid-drag.
A node React Flow has not measured yet counts at FALLBACK_SIZE.

<a id="interface-toFlowEdges"></a>

**`toFlowEdges`** · `src/frontend/features/editor/architecture/architectureFlow.ts:58-60` · function · ×1 files · ×2 uses

```ts
export function toFlowEdges(edges: DiagramEdge[]): GraphFlowEdge[]
```

<a id="interface-toFlowNodes"></a>

**`toFlowNodes`** · `src/frontend/features/editor/architecture/architectureFlow.ts:40-56` · function · ×1 files · ×1 uses

```ts
export function toFlowNodes(nodes: DiagramNode[], onNodeChange: ArchitectureNodeData["onChange"], kinds: readonly string[], claimAutoEdit?: ArchitectureNodeData["claimAutoEdit"], remove?: NodeRemoval): GraphFlowNode[]
```

React Flow wants a parent before its children, and each child positioned
relative to its parent; the graph keeps absolute positions throughout.
