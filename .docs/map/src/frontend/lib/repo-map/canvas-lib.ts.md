# `src/frontend/lib/repo-map/canvas-lib.ts`

The map canvas's computations, free of DOM: the layout as nested circles, which nodes stand for which at a zoom,…

## Directory

- [`src/frontend/lib/repo-map/`](../repo-map.md)

## Imports

- [`src/frontend/lib/repo-map/nodes.ts`](nodes.ts.md)
- [`src/frontend/lib/repo-map/types.ts`](types.ts.md)

## Imported by

- [`src/frontend/lib/repo-map/canvas.ts`](canvas.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AggregatedEdge`](#interface-AggregatedEdge) | interface | ×1 | ×6 |  | `src/frontend/lib/repo-map/canvas-lib.ts:368-373` |
| [`CanvasLayout`](#interface-CanvasLayout) | interface | ×1 | ×13 |  | `src/frontend/lib/repo-map/canvas-lib.ts:54-63` |
| [`ImportAdjacency`](#interface-ImportAdjacency) | interface | ×1 | ×2 | By node index. | `src/frontend/lib/repo-map/canvas-lib.ts:392-395` |
| [`IndexEdge`](#interface-IndexEdge) | interface | ×1 | ×2 |  | `src/frontend/lib/repo-map/canvas-lib.ts:65-68` |
| [`LabelBox`](#interface-LabelBox) | interface | ×1 | ×1 |  | `src/frontend/lib/repo-map/canvas-lib.ts:485-493` |
| [`LayoutNode`](#interface-LayoutNode) | interface | ×1 | ×7 |  | `src/frontend/lib/repo-map/canvas-lib.ts:38-52` |
| [`NeighbourDirection`](#interface-NeighbourDirection) | type | ×1 | ×1 | "imports": the origin depends on it; "importedBy": it depends on the origin; "both": reached either way. | `src/frontend/lib/repo-map/canvas-lib.ts:408` |
| [`Neighbourhood`](#interface-Neighbourhood) | interface | ×1 | ×4 |  | `src/frontend/lib/repo-map/canvas-lib.ts:422-428` |
| [`OpeningOrder`](#interface-OpeningOrder) | interface | ×1 | ×3 | The directories in the order they open while zooming in. | `src/frontend/lib/repo-map/canvas-lib.ts:341-345` |
| [`aggregateEdges`](#interface-aggregateEdges) | function | ×1 | ×3 | One edge per ordered pair of distinct representatives. | `src/frontend/lib/repo-map/canvas-lib.ts:376-389` |
| [`buildLayout`](#interface-buildLayout) | function | ×1 | ×1 | Positions depend only on the set of nodes and their sizes, never on the input's order. | `src/frontend/lib/repo-map/canvas-lib.ts:75-96` |
| [`importAdjacency`](#interface-importAdjacency) | function | ×1 | ×1 |  | `src/frontend/lib/repo-map/canvas-lib.ts:397-405` |
| [`neighbourhood`](#interface-neighbourhood) | function | ×1 | ×1 | Follows imports only outwards or only inwards, never mixed: a sibling that merely shares a dependency is not reached. | `src/frontend/lib/repo-map/canvas-lib.ts:431-443` |
| [`openedCount`](#interface-openedCount) | function | ×1 | ×3 | The first that many directories of `order` are open at `scale`. | `src/frontend/lib/repo-map/canvas-lib.ts:357-366` |
| [`openingOrder`](#interface-openingOrder) | function | ×1 | ×2 | Each directory opens at the scale that draws its circle `openingRadius(directory)` large (screen px). | `src/frontend/lib/repo-map/canvas-lib.ts:348-354` |
| [`representatives`](#interface-representatives) | function | ×1 | ×3 | Per node index, the node drawn for it: itself when every directory above it is open, else the outermost folded one. | `src/frontend/lib/repo-map/canvas-lib.ts:329-338` |
| [`selectLabels`](#interface-selectLabels) | function | ×1 | ×1 | By priority, each box that overlaps none taken before it. | `src/frontend/lib/repo-map/canvas-lib.ts:498-514` |
| [`topologySignature`](#interface-topologySignature) | function | ×1 | ×1 | Equal for graphs with the same nodes and edges, whatever their states and sizes. | `src/frontend/lib/repo-map/canvas-lib.ts:16-20` |
| [`withAlpha`](#interface-withAlpha) | function | ×1 | ×3 | `hexColor` is `#RRGGBB`. | `src/frontend/lib/repo-map/canvas-lib.ts:10-13` |
| [`Neighbour`](#interface-Neighbour) | interface | ×0 | ×0 |  | `src/frontend/lib/repo-map/canvas-lib.ts:410-414` |
| [`NeighbourhoodEdge`](#interface-NeighbourhoodEdge) | interface | ×0 | ×0 | An import on a shortest path from the origin; `hops` is its far end's distance. | `src/frontend/lib/repo-map/canvas-lib.ts:417-420` |
| [`boxesOverlap`](#interface-boxesOverlap) | function | ×0 | ×0 |  | `src/frontend/lib/repo-map/canvas-lib.ts:528-532` |
| [`fileRadius`](#interface-fileRadius) | function | ×0 | ×0 | Grows with a file's size, logarithmically: a lockfile must not dwarf the rest. | `src/frontend/lib/repo-map/canvas-lib.ts:32-36` |
| [`nodeLabel`](#interface-nodeLabel) | function | ×0 | ×0 | The last segment of the path, a directory's with its "/". | `src/frontend/lib/repo-map/canvas-lib.ts:23-27` |
| [`packSiblings`](#interface-packSiblings) | function | ×0 | ×0 | Places `circles` (their radius set) tangent to each other without overlap around (0, 0); answers the enclosing radius. | `src/frontend/lib/repo-map/canvas-lib.ts:186-197` |

<a id="interface-AggregatedEdge"></a>

**`AggregatedEdge`** · `src/frontend/lib/repo-map/canvas-lib.ts:368-373` · interface · ×1 files · ×6 uses

```ts
export interface AggregatedEdge
```

<a id="interface-CanvasLayout"></a>

**`CanvasLayout`** · `src/frontend/lib/repo-map/canvas-lib.ts:54-63` · interface · ×1 files · ×13 uses

```ts
export interface CanvasLayout
```

<a id="interface-ImportAdjacency"></a>

**`ImportAdjacency`** · `src/frontend/lib/repo-map/canvas-lib.ts:392-395` · interface · ×1 files · ×2 uses

```ts
export interface ImportAdjacency
```

By node index.

<a id="interface-IndexEdge"></a>

**`IndexEdge`** · `src/frontend/lib/repo-map/canvas-lib.ts:65-68` · interface · ×1 files · ×2 uses

```ts
export interface IndexEdge
```

<a id="interface-LabelBox"></a>

**`LabelBox`** · `src/frontend/lib/repo-map/canvas-lib.ts:485-493` · interface · ×1 files · ×1 uses

```ts
export interface LabelBox
```

<a id="interface-LayoutNode"></a>

**`LayoutNode`** · `src/frontend/lib/repo-map/canvas-lib.ts:38-52` · interface · ×1 files · ×7 uses

```ts
export interface LayoutNode
```

<a id="interface-NeighbourDirection"></a>

**`NeighbourDirection`** · `src/frontend/lib/repo-map/canvas-lib.ts:408` · type · ×1 files · ×1 uses

```ts
export type NeighbourDirection
```

"imports": the origin depends on it; "importedBy": it depends on the origin; "both": reached either way.

<a id="interface-Neighbourhood"></a>

**`Neighbourhood`** · `src/frontend/lib/repo-map/canvas-lib.ts:422-428` · interface · ×1 files · ×4 uses

```ts
export interface Neighbourhood
```

<a id="interface-OpeningOrder"></a>

**`OpeningOrder`** · `src/frontend/lib/repo-map/canvas-lib.ts:341-345` · interface · ×1 files · ×3 uses

```ts
export interface OpeningOrder
```

The directories in the order they open while zooming in.

<a id="interface-aggregateEdges"></a>

**`aggregateEdges`** · `src/frontend/lib/repo-map/canvas-lib.ts:376-389` · function · ×1 files · ×3 uses

```ts
export function aggregateEdges(edges: readonly IndexEdge[], representative: Int32Array): AggregatedEdge[]
```

One edge per ordered pair of distinct representatives.

<a id="interface-buildLayout"></a>

**`buildLayout`** · `src/frontend/lib/repo-map/canvas-lib.ts:75-96` · function · ×1 files · ×1 uses

```ts
export function buildLayout(graph: Pick<MapGraph, "nodes" | "edges">): CanvasLayout
```

Positions depend only on the set of nodes and their sizes, never on the input's order.

<a id="interface-importAdjacency"></a>

**`importAdjacency`** · `src/frontend/lib/repo-map/canvas-lib.ts:397-405` · function · ×1 files · ×1 uses

```ts
export function importAdjacency(nodeCount: number, edges: readonly IndexEdge[]): ImportAdjacency
```

<a id="interface-neighbourhood"></a>

**`neighbourhood`** · `src/frontend/lib/repo-map/canvas-lib.ts:431-443` · function · ×1 files · ×1 uses

```ts
export function neighbourhood(layout: CanvasLayout, adjacency: ImportAdjacency, origin: number, maxHops: number): Neighbourhood
```

Follows imports only outwards or only inwards, never mixed: a sibling that merely shares a dependency is not reached.

<a id="interface-openedCount"></a>

**`openedCount`** · `src/frontend/lib/repo-map/canvas-lib.ts:357-366` · function · ×1 files · ×3 uses

```ts
export function openedCount(order: OpeningOrder, scale: number): number
```

The first that many directories of `order` are open at `scale`.

<a id="interface-openingOrder"></a>

**`openingOrder`** · `src/frontend/lib/repo-map/canvas-lib.ts:348-354` · function · ×1 files · ×2 uses

```ts
export function openingOrder(layout: CanvasLayout, openingRadius: (directory: LayoutNode) => number): OpeningOrder
```

Each directory opens at the scale that draws its circle `openingRadius(directory)` large (screen px).

<a id="interface-representatives"></a>

**`representatives`** · `src/frontend/lib/repo-map/canvas-lib.ts:329-338` · function · ×1 files · ×3 uses

```ts
export function representatives(layout: CanvasLayout, isOpen: (directory: number) => boolean): Int32Array
```

Per node index, the node drawn for it: itself when every directory above it is open, else the outermost folded one.

<a id="interface-selectLabels"></a>

**`selectLabels`** · `src/frontend/lib/repo-map/canvas-lib.ts:498-514` · function · ×1 files · ×1 uses

```ts
export function selectLabels<Box extends LabelBox>(candidates: readonly Box[]): Box[]
```

By priority, each box that overlaps none taken before it.

<a id="interface-topologySignature"></a>

**`topologySignature`** · `src/frontend/lib/repo-map/canvas-lib.ts:16-20` · function · ×1 files · ×1 uses

```ts
export function topologySignature(graph: Pick<MapGraph, "nodes" | "edges">): string
```

Equal for graphs with the same nodes and edges, whatever their states and sizes.

<a id="interface-withAlpha"></a>

**`withAlpha`** · `src/frontend/lib/repo-map/canvas-lib.ts:10-13` · function · ×1 files · ×3 uses

```ts
export function withAlpha(hexColor: string, alpha: number): string
```

`hexColor` is `#RRGGBB`.

<a id="interface-Neighbour"></a>

**`Neighbour`** · `src/frontend/lib/repo-map/canvas-lib.ts:410-414` · interface · ×0 files · ×0 uses

```ts
export interface Neighbour
```

<a id="interface-NeighbourhoodEdge"></a>

**`NeighbourhoodEdge`** · `src/frontend/lib/repo-map/canvas-lib.ts:417-420` · interface · ×0 files · ×0 uses

```ts
export interface NeighbourhoodEdge extends IndexEdge
```

An import on a shortest path from the origin; `hops` is its far end's distance.

<a id="interface-boxesOverlap"></a>

**`boxesOverlap`** · `src/frontend/lib/repo-map/canvas-lib.ts:528-532` · function · ×0 files · ×0 uses

```ts
export function boxesOverlap(first: LabelBox, second: LabelBox): boolean
```

<a id="interface-fileRadius"></a>

**`fileRadius`** · `src/frontend/lib/repo-map/canvas-lib.ts:32-36` · function · ×0 files · ×0 uses

```ts
export function fileRadius(node: FileNode): number
```

Grows with a file's size, logarithmically: a lockfile must not dwarf the rest.

<a id="interface-nodeLabel"></a>

**`nodeLabel`** · `src/frontend/lib/repo-map/canvas-lib.ts:23-27` · function · ×0 files · ×0 uses

```ts
export function nodeLabel(node: MapNode): string
```

The last segment of the path, a directory's with its "/".

<a id="interface-packSiblings"></a>

**`packSiblings`** · `src/frontend/lib/repo-map/canvas-lib.ts:186-197` · function · ×0 files · ×0 uses

```ts
export function packSiblings(circles: readonly Circle[]): number
```

Places `circles` (their radius set) tangent to each other without overlap around (0, 0); answers the enclosing radius.
