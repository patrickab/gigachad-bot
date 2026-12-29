# `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts`

Computes the explorer canvas's circle layout, folding, import neighbourhoods and label choice, without a browser.

The canvas draws a repository as nested circles: a file is sized by its bytes, a directory encloses its content. This file holds the calculations behind that picture so they can be tested without a page; the canvas itself owns camera, input and drawing.

Consumes:
- A graph document in which every node's parent directory and the root "/" are nodes, and every imports edge joins two existing nodes
- The parent of a node id from client-lib.ts

Provides:
- A layout that is the same in every session for the same nodes and sizes
- For a set of open directories, which drawn node stands for each file, and imports merged into weighted edges between drawn nodes
- The nodes within N import hops of a node, split into what it depends on and what depends on it
- A signature by which a reload can tell that the topology is unchanged

Invariants:
- Positions depend only on the node set and sizes: nodes are ordered by id in code units, siblings by radius then id, never by input order
- Layout indices follow the sorted ids and are valid only for the layout they came from
- Neighbourhood walks follow imports in one direction only, so a node that merely shares a dependency is not reached
- Merged edges keep the order of first appearance; the canvas relies on it to keep the nearest hops within its budget

Facts:
- Building a layout throws when a parent directory, the root or an imports edge's end is missing from the graph
- File sizes are not part of the topology signature: a reload that only changes sizes keeps the old circles
- File radii grow logarithmically so a lockfile or generated bundle does not dwarf the rest; a directory's radius follows from its packed content
- A directory as origin stands for everything below it, so imports inside it are left out of its neighbourhood
- The sibling packing is adapted from d3-hierarchy (ISC); its licence text is `packages/memory-store/ts/repo_map/visualize/vendor/LICENSE.d3-hierarchy.txt`
- Colours passed for alpha blending must be six-digit `#RRGGBB`

## Directory

- [`packages/memory-store/ts/repo_map/visualize/client/`](../client.md)

## Imports

- [`packages/memory-store/ts/repo_map/index.ts`](../../index.ts.md)
- [`packages/memory-store/ts/repo_map/paths.ts`](../../paths.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client-lib.ts`](../client-lib.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/types.ts`](../types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/visualize/client/canvas.ts`](canvas.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AggregatedEdge`](#interface-AggregatedEdge) | interface | ×1 | ×6 |  | `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:370-375` |
| [`CanvasLayout`](#interface-CanvasLayout) | interface | ×1 | ×13 |  | `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:56-65` |
| [`ImportAdjacency`](#interface-ImportAdjacency) | interface | ×1 | ×2 | By node index. | `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:394-397` |
| [`IndexEdge`](#interface-IndexEdge) | interface | ×1 | ×2 |  | `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:67-70` |
| [`LabelBox`](#interface-LabelBox) | interface | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:487-495` |
| [`LayoutNode`](#interface-LayoutNode) | interface | ×1 | ×6 |  | `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:40-54` |
| [`NeighbourDirection`](#interface-NeighbourDirection) | type | ×1 | ×1 | "imports": the origin depends on it; "importedBy": it depends on the origin; "both": reached either way. | `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:410` |
| [`Neighbourhood`](#interface-Neighbourhood) | interface | ×1 | ×4 |  | `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:424-430` |
| [`OpeningOrder`](#interface-OpeningOrder) | interface | ×1 | ×3 | The directories in the order they open while zooming in. | `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:343-347` |
| [`aggregateEdges`](#interface-aggregateEdges) | function | ×1 | ×3 | One edge per ordered pair of distinct representatives. | `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:378-391` |
| [`buildLayout`](#interface-buildLayout) | function | ×1 | ×1 | Positions depend only on the set of nodes and their sizes, never on the input's order. | `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:77-98` |
| [`importAdjacency`](#interface-importAdjacency) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:399-407` |
| [`neighbourhood`](#interface-neighbourhood) | function | ×1 | ×1 | Follows imports only outwards or only inwards, never mixed: a sibling that merely shares a dependency is not reached. | `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:433-445` |
| [`openedCount`](#interface-openedCount) | function | ×1 | ×3 | The first that many directories of `order` are open at `scale`. | `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:359-368` |
| [`openingOrder`](#interface-openingOrder) | function | ×1 | ×2 | Each directory opens at the scale that draws its circle `openingRadius(directory)` large (screen px). | `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:350-356` |
| [`representatives`](#interface-representatives) | function | ×1 | ×3 | Per node index, the node drawn for it: itself when every directory above it is open, else the outermost folded one. | `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:331-340` |
| [`selectLabels`](#interface-selectLabels) | function | ×1 | ×1 | By priority, each box that overlaps none taken before it. | `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:500-516` |
| [`topologySignature`](#interface-topologySignature) | function | ×1 | ×1 | Equal for graphs with the same nodes and edges, whatever their states and sizes. | `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:18-22` |
| [`withAlpha`](#interface-withAlpha) | function | ×1 | ×3 | `hexColor` is `#RRGGBB`. | `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:12-15` |
| [`Neighbour`](#interface-Neighbour) | interface | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:412-416` |
| [`NeighbourhoodEdge`](#interface-NeighbourhoodEdge) | interface | ×0 | ×0 | An import on a shortest path from the origin; `hops` is its far end's distance. | `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:419-422` |
| [`boxesOverlap`](#interface-boxesOverlap) | function | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:530-534` |
| [`fileRadius`](#interface-fileRadius) | function | ×0 | ×0 | Grows with a file's size, logarithmically: a lockfile must not dwarf the rest. | `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:34-38` |
| [`nodeLabel`](#interface-nodeLabel) | function | ×0 | ×0 | The last segment of the path, a directory's with its "/". | `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:25-29` |
| [`packSiblings`](#interface-packSiblings) | function | ×0 | ×0 | Places `circles` (their radius set) tangent to each other without overlap around (0, 0); answers the enclosing radius. | `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:188-199` |

<a id="interface-AggregatedEdge"></a>

**`AggregatedEdge`** · `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:370-375` · interface · ×1 files · ×6 uses

```ts
export interface AggregatedEdge
```

<a id="interface-CanvasLayout"></a>

**`CanvasLayout`** · `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:56-65` · interface · ×1 files · ×13 uses

```ts
export interface CanvasLayout
```

<a id="interface-ImportAdjacency"></a>

**`ImportAdjacency`** · `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:394-397` · interface · ×1 files · ×2 uses

```ts
export interface ImportAdjacency
```

By node index.

<a id="interface-IndexEdge"></a>

**`IndexEdge`** · `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:67-70` · interface · ×1 files · ×2 uses

```ts
export interface IndexEdge
```

<a id="interface-LabelBox"></a>

**`LabelBox`** · `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:487-495` · interface · ×1 files · ×1 uses

```ts
export interface LabelBox
```

<a id="interface-LayoutNode"></a>

**`LayoutNode`** · `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:40-54` · interface · ×1 files · ×6 uses

```ts
export interface LayoutNode
```

<a id="interface-NeighbourDirection"></a>

**`NeighbourDirection`** · `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:410` · type · ×1 files · ×1 uses

```ts
export type NeighbourDirection
```

"imports": the origin depends on it; "importedBy": it depends on the origin; "both": reached either way.

<a id="interface-Neighbourhood"></a>

**`Neighbourhood`** · `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:424-430` · interface · ×1 files · ×4 uses

```ts
export interface Neighbourhood
```

<a id="interface-OpeningOrder"></a>

**`OpeningOrder`** · `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:343-347` · interface · ×1 files · ×3 uses

```ts
export interface OpeningOrder
```

The directories in the order they open while zooming in.

<a id="interface-aggregateEdges"></a>

**`aggregateEdges`** · `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:378-391` · function · ×1 files · ×3 uses

```ts
export function aggregateEdges(edges: readonly IndexEdge[], representative: Int32Array): AggregatedEdge[]
```

One edge per ordered pair of distinct representatives.

<a id="interface-buildLayout"></a>

**`buildLayout`** · `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:77-98` · function · ×1 files · ×1 uses

```ts
export function buildLayout(graph: Pick<MapGraph, "nodes" | "edges">): CanvasLayout
```

Positions depend only on the set of nodes and their sizes, never on the input's order.

<a id="interface-importAdjacency"></a>

**`importAdjacency`** · `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:399-407` · function · ×1 files · ×1 uses

```ts
export function importAdjacency(nodeCount: number, edges: readonly IndexEdge[]): ImportAdjacency
```

<a id="interface-neighbourhood"></a>

**`neighbourhood`** · `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:433-445` · function · ×1 files · ×1 uses

```ts
export function neighbourhood(layout: CanvasLayout, adjacency: ImportAdjacency, origin: number, maxHops: number): Neighbourhood
```

Follows imports only outwards or only inwards, never mixed: a sibling that merely shares a dependency is not reached.

<a id="interface-openedCount"></a>

**`openedCount`** · `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:359-368` · function · ×1 files · ×3 uses

```ts
export function openedCount(order: OpeningOrder, scale: number): number
```

The first that many directories of `order` are open at `scale`.

<a id="interface-openingOrder"></a>

**`openingOrder`** · `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:350-356` · function · ×1 files · ×2 uses

```ts
export function openingOrder(layout: CanvasLayout, openingRadius: (directory: LayoutNode) => number): OpeningOrder
```

Each directory opens at the scale that draws its circle `openingRadius(directory)` large (screen px).

<a id="interface-representatives"></a>

**`representatives`** · `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:331-340` · function · ×1 files · ×3 uses

```ts
export function representatives(layout: CanvasLayout, isOpen: (directory: number) => boolean): Int32Array
```

Per node index, the node drawn for it: itself when every directory above it is open, else the outermost folded one.

<a id="interface-selectLabels"></a>

**`selectLabels`** · `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:500-516` · function · ×1 files · ×1 uses

```ts
export function selectLabels<Box extends LabelBox>(candidates: readonly Box[]): Box[]
```

By priority, each box that overlaps none taken before it.

<a id="interface-topologySignature"></a>

**`topologySignature`** · `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:18-22` · function · ×1 files · ×1 uses

```ts
export function topologySignature(graph: Pick<MapGraph, "nodes" | "edges">): string
```

Equal for graphs with the same nodes and edges, whatever their states and sizes.

<a id="interface-withAlpha"></a>

**`withAlpha`** · `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:12-15` · function · ×1 files · ×3 uses

```ts
export function withAlpha(hexColor: string, alpha: number): string
```

`hexColor` is `#RRGGBB`.

<a id="interface-Neighbour"></a>

**`Neighbour`** · `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:412-416` · interface · ×0 files · ×0 uses

```ts
export interface Neighbour
```

<a id="interface-NeighbourhoodEdge"></a>

**`NeighbourhoodEdge`** · `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:419-422` · interface · ×0 files · ×0 uses

```ts
export interface NeighbourhoodEdge extends IndexEdge
```

An import on a shortest path from the origin; `hops` is its far end's distance.

<a id="interface-boxesOverlap"></a>

**`boxesOverlap`** · `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:530-534` · function · ×0 files · ×0 uses

```ts
export function boxesOverlap(first: LabelBox, second: LabelBox): boolean
```

<a id="interface-fileRadius"></a>

**`fileRadius`** · `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:34-38` · function · ×0 files · ×0 uses

```ts
export function fileRadius(node: FileNode): number
```

Grows with a file's size, logarithmically: a lockfile must not dwarf the rest.

<a id="interface-nodeLabel"></a>

**`nodeLabel`** · `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:25-29` · function · ×0 files · ×0 uses

```ts
export function nodeLabel(node: MapNode): string
```

The last segment of the path, a directory's with its "/".

<a id="interface-packSiblings"></a>

**`packSiblings`** · `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:188-199` · function · ×0 files · ×0 uses

```ts
export function packSiblings(circles: readonly Circle[]): number
```

Places `circles` (their radius set) tangent to each other without overlap around (0, 0); answers the enclosing radius.
