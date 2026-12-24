# `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts`

Computes the explorer canvas's circle layout, folding, import neighbourhoods and label choice, without a browser.

The canvas draws a repository as nested circles: a file is sized by its bytes, a directory encloses its content. This file holds the calculations behind that picture so they can be tested without a page; the canvas itself owns camera, input and drawing.

Consumes:
- A graph document in which every node's parent directory and the root "/" are nodes, and every imports edge joins two existing nodes
- Node id conventions (parent and ancestors of an id) from client-lib.ts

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
- The sibling packing is adapted from d3-hierarchy (ISC); its licence is in `packages/memory-store/ts/repo_map/visualize/vendor/LICENSE.d3-hierarchy.txt`, not at the path the header names
- Colours passed for alpha blending must be six-digit `#RRGGBB`

## Directory

- [`packages/memory-store/ts/repo_map/visualize/client/`](../client.md)

## Imports

- [`packages/memory-store/ts/repo_map/index.ts`](../../index.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client-lib.ts`](../client-lib.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/types.ts`](../types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/visualize/client/canvas.ts`](canvas.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AggregatedEdge`](#interface-AggregatedEdge) | interface | ×1 | ×6 |  | `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:412-417` |
| [`CanvasLayout`](#interface-CanvasLayout) | interface | ×1 | ×13 |  | `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:88-97` |
| [`ImportAdjacency`](#interface-ImportAdjacency) | interface | ×1 | ×2 | Per node index, what it imports and what imports it. | `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:438-441` |
| [`IndexEdge`](#interface-IndexEdge) | interface | ×1 | ×2 |  | `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:99-102` |
| [`LabelBox`](#interface-LabelBox) | interface | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:537-545` |
| [`LayoutNode`](#interface-LayoutNode) | interface | ×1 | ×6 |  | `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:72-86` |
| [`NeighbourDirection`](#interface-NeighbourDirection) | type | ×1 | ×1 | "imports": the origin depends on it; "importedBy": it depends on the origin; "both": reached either way. | `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:454` |
| [`Neighbourhood`](#interface-Neighbourhood) | interface | ×1 | ×4 |  | `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:468-475` |
| [`OpeningOrder`](#interface-OpeningOrder) | interface | ×1 | ×3 | The directories in the order they open while zooming in, each with the scale from which it is open. | `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:385-389` |
| [`aggregateEdges`](#interface-aggregateEdges) | function | ×1 | ×3 | One edge per ordered pair of distinct representatives, counting the imports between what they stand for. | `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:420-433` |
| [`buildLayout`](#interface-buildLayout) | function | ×1 | ×1 | The positions of every node of `graph`; equal for an equal set of nodes and sizes whatever their order. | `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:109-129` |
| [`importAdjacency`](#interface-importAdjacency) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:443-451` |
| [`neighbourhood`](#interface-neighbourhood) | function | ×1 | ×1 | The nodes up to `maxHops` imports away from `origin`, following imports only outwards (what it depends on) or only… | `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:481-493` |
| [`openedCount`](#interface-openedCount) | function | ×1 | ×3 | How many directories of `order` are open at `scale`: as the open set only grows with the scale, it names the set. | `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:401-410` |
| [`openingOrder`](#interface-openingOrder) | function | ×1 | ×2 | Each directory opens at the scale that draws its circle `openingRadius(directory)` large (screen px). | `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:392-398` |
| [`representatives`](#interface-representatives) | function | ×1 | ×3 | Per node index, the index of the node drawn for it: itself when every directory above it is open, else the outermost… | `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:373-382` |
| [`selectLabels`](#interface-selectLabels) | function | ×1 | ×1 | The boxes to draw: by priority (then key), each one that overlaps none taken before it. | `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:550-566` |
| [`topologySignature`](#interface-topologySignature) | function | ×1 | ×1 | The node ids and the edges with their kind; equal signatures let a reload keep the layout. | `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:26-30` |
| [`withAlpha`](#interface-withAlpha) | function | ×1 | ×3 | `#RRGGBB` plus an alpha as `rgba(...)`, for the canvas. | `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:20-23` |
| [`Neighbour`](#interface-Neighbour) | interface | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:456-460` |
| [`NeighbourhoodEdge`](#interface-NeighbourhoodEdge) | interface | ×0 | ×0 | An import on a shortest path from the origin; `hops` is its far end's distance. | `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:463-466` |
| [`boxesOverlap`](#interface-boxesOverlap) | function | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:580-584` |
| [`descendantFileCounts`](#interface-descendantFileCounts) | function | ×0 | ×0 | Per directory id, the number of files anywhere below it. | `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:45-52` |
| [`nodeLabel`](#interface-nodeLabel) | function | ×0 | ×0 | The short name the graph draws beside a node: the last path segment, a directory with its "/". | `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:33-37` |
| [`nodeRadius`](#interface-nodeRadius) | function | ×0 | ×0 | A node's drawn radius: a file by its size, a directory by the files below it. Logarithmic, so a lockfile or a generated… | `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:61-68` |
| [`packSiblings`](#interface-packSiblings) | function | ×0 | ×0 | Places `circles` (their radius set) tangent to each other without overlap around (0, 0); answers the enclosing radius. | `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:225-236` |
| [`parentIdOf`](#interface-parentIdOf) | function | ×0 | ×0 | The id of the directory directly holding a node; null for the root directory. | `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:40-42` |

<a id="interface-AggregatedEdge"></a>

**`AggregatedEdge`** · `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:412-417` · interface · ×1 files · ×6 uses

```ts
export interface AggregatedEdge
```

<a id="interface-CanvasLayout"></a>

**`CanvasLayout`** · `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:88-97` · interface · ×1 files · ×13 uses

```ts
export interface CanvasLayout
```

<a id="interface-ImportAdjacency"></a>

**`ImportAdjacency`** · `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:438-441` · interface · ×1 files · ×2 uses

```ts
export interface ImportAdjacency
```

Per node index, what it imports and what imports it.

<a id="interface-IndexEdge"></a>

**`IndexEdge`** · `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:99-102` · interface · ×1 files · ×2 uses

```ts
export interface IndexEdge
```

<a id="interface-LabelBox"></a>

**`LabelBox`** · `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:537-545` · interface · ×1 files · ×1 uses

```ts
export interface LabelBox
```

<a id="interface-LayoutNode"></a>

**`LayoutNode`** · `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:72-86` · interface · ×1 files · ×6 uses

```ts
export interface LayoutNode
```

<a id="interface-NeighbourDirection"></a>

**`NeighbourDirection`** · `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:454` · type · ×1 files · ×1 uses

```ts
export type NeighbourDirection
```

"imports": the origin depends on it; "importedBy": it depends on the origin; "both": reached either way.

<a id="interface-Neighbourhood"></a>

**`Neighbourhood`** · `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:468-475` · interface · ×1 files · ×4 uses

```ts
export interface Neighbourhood
```

<a id="interface-OpeningOrder"></a>

**`OpeningOrder`** · `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:385-389` · interface · ×1 files · ×3 uses

```ts
export interface OpeningOrder
```

The directories in the order they open while zooming in, each with the scale from which it is open.

<a id="interface-aggregateEdges"></a>

**`aggregateEdges`** · `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:420-433` · function · ×1 files · ×3 uses

```ts
export function aggregateEdges(edges: readonly IndexEdge[], representative: Int32Array): AggregatedEdge[]
```

One edge per ordered pair of distinct representatives, counting the imports between what they stand for.

<a id="interface-buildLayout"></a>

**`buildLayout`** · `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:109-129` · function · ×1 files · ×1 uses

```ts
export function buildLayout(graph: Pick<MapGraph, "nodes" | "edges">): CanvasLayout
```

The positions of every node of `graph`; equal for an equal set of nodes and sizes whatever their order.

<a id="interface-importAdjacency"></a>

**`importAdjacency`** · `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:443-451` · function · ×1 files · ×1 uses

```ts
export function importAdjacency(nodeCount: number, edges: readonly IndexEdge[]): ImportAdjacency
```

<a id="interface-neighbourhood"></a>

**`neighbourhood`** · `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:481-493` · function · ×1 files · ×1 uses

```ts
export function neighbourhood(layout: CanvasLayout, adjacency: ImportAdjacency, origin: number, maxHops: number): Neighbourhood
```

The nodes up to `maxHops` imports away from `origin`, following imports only outwards (what it depends on) or only
inwards (what depends on it), never mixed: a sibling that merely shares a dependency is not reached.

<a id="interface-openedCount"></a>

**`openedCount`** · `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:401-410` · function · ×1 files · ×3 uses

```ts
export function openedCount(order: OpeningOrder, scale: number): number
```

How many directories of `order` are open at `scale`: as the open set only grows with the scale, it names the set.

<a id="interface-openingOrder"></a>

**`openingOrder`** · `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:392-398` · function · ×1 files · ×2 uses

```ts
export function openingOrder(layout: CanvasLayout, openingRadius: (directory: LayoutNode) => number): OpeningOrder
```

Each directory opens at the scale that draws its circle `openingRadius(directory)` large (screen px).

<a id="interface-representatives"></a>

**`representatives`** · `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:373-382` · function · ×1 files · ×3 uses

```ts
export function representatives(layout: CanvasLayout, isOpen: (directory: number) => boolean): Int32Array
```

Per node index, the index of the node drawn for it: itself when every directory above it is open, else the
outermost directory above it that is folded (the nearest folded ancestor whose own ancestors are all open).

<a id="interface-selectLabels"></a>

**`selectLabels`** · `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:550-566` · function · ×1 files · ×1 uses

```ts
export function selectLabels<Box extends LabelBox>(candidates: readonly Box[]): Box[]
```

The boxes to draw: by priority (then key), each one that overlaps none taken before it.

<a id="interface-topologySignature"></a>

**`topologySignature`** · `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:26-30` · function · ×1 files · ×1 uses

```ts
export function topologySignature(graph: Pick<MapGraph, "nodes" | "edges">): string
```

The node ids and the edges with their kind; equal signatures let a reload keep the layout.

<a id="interface-withAlpha"></a>

**`withAlpha`** · `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:20-23` · function · ×1 files · ×3 uses

```ts
export function withAlpha(hexColor: string, alpha: number): string
```

`#RRGGBB` plus an alpha as `rgba(...)`, for the canvas.

<a id="interface-Neighbour"></a>

**`Neighbour`** · `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:456-460` · interface · ×0 files · ×0 uses

```ts
export interface Neighbour
```

<a id="interface-NeighbourhoodEdge"></a>

**`NeighbourhoodEdge`** · `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:463-466` · interface · ×0 files · ×0 uses

```ts
export interface NeighbourhoodEdge extends IndexEdge
```

An import on a shortest path from the origin; `hops` is its far end's distance.

<a id="interface-boxesOverlap"></a>

**`boxesOverlap`** · `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:580-584` · function · ×0 files · ×0 uses

```ts
export function boxesOverlap(first: LabelBox, second: LabelBox): boolean
```

<a id="interface-descendantFileCounts"></a>

**`descendantFileCounts`** · `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:45-52` · function · ×0 files · ×0 uses

```ts
export function descendantFileCounts(nodes: readonly MapNode[]): Map<string, number>
```

Per directory id, the number of files anywhere below it.

<a id="interface-nodeLabel"></a>

**`nodeLabel`** · `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:33-37` · function · ×0 files · ×0 uses

```ts
export function nodeLabel(node: MapNode): string
```

The short name the graph draws beside a node: the last path segment, a directory with its "/".

<a id="interface-nodeRadius"></a>

**`nodeRadius`** · `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:61-68` · function · ×0 files · ×0 uses

```ts
export function nodeRadius(node: MapNode, descendantFiles: number): number
```

A node's drawn radius: a file by its size, a directory by the files below it.
Logarithmic, so a lockfile or a generated bundle does not dwarf the rest: 1 KB ≈ 4.7, 10 KB ≈ 8.7, 100 KB ≈ 13.2.

<a id="interface-packSiblings"></a>

**`packSiblings`** · `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:225-236` · function · ×0 files · ×0 uses

```ts
export function packSiblings(circles: readonly Circle[]): number
```

Places `circles` (their radius set) tangent to each other without overlap around (0, 0); answers the enclosing radius.

<a id="interface-parentIdOf"></a>

**`parentIdOf`** · `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts:40-42` · function · ×0 files · ×0 uses

```ts
export function parentIdOf(node: MapNode): string | null
```

The id of the directory directly holding a node; null for the root directory.
