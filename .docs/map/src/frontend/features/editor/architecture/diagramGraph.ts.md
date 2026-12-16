# `src/frontend/features/editor/architecture/diagramGraph.ts`

The graph the architecture surface draws, and the adapter between it and LikeC4: a parsed view becomes a graph, and an…

## Directory

- [`src/frontend/features/editor/architecture/`](../architecture.md)

## Imports

- [`src/frontend/lib/domain/architecture.ts`](../../../lib/domain/architecture.ts.md)

## Imported by

- [`src/frontend/features/editor/architecture/ArchitectureDiagramSurface.tsx`](ArchitectureDiagramSurface.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureEdge.tsx`](ArchitectureEdge.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureNodeCard.tsx`](ArchitectureNodeCard.tsx.md)
- [`src/frontend/features/editor/architecture/architectureFlow.ts`](architectureFlow.ts.md)
- [`src/frontend/features/editor/architecture/graphEdits.ts`](graphEdits.ts.md)
- [`src/frontend/features/editor/architecture/useArchitectureView.ts`](useArchitectureView.ts.md)
- [`src/frontend/features/editor/architecture/useEdgeGeometry.ts`](useEdgeGeometry.ts.md)
- [`src/frontend/features/editor/architecture/useNodeClipboard.ts`](useNodeClipboard.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DiagramEdge`](#interface-DiagramEdge) | interface | ×4 | ×6 |  | `src/frontend/features/editor/architecture/diagramGraph.ts:21-29` |
| [`DiagramNode`](#interface-DiagramNode) | interface | ×4 | ×16 |  | `src/frontend/features/editor/architecture/diagramGraph.ts:5-19` |
| [`DiagramGraph`](#interface-DiagramGraph) | interface | ×3 | ×7 |  | `src/frontend/features/editor/architecture/diagramGraph.ts:31-34` |
| [`isDraft`](#interface-isDraft) | constant | ×3 | ×4 |  | `src/frontend/features/editor/architecture/diagramGraph.ts:38` |
| [`nextDraftId`](#interface-nextDraftId) | function | ×2 | ×3 |  | `src/frontend/features/editor/architecture/diagramGraph.ts:40-45` |
| [`diffGraph`](#interface-diffGraph) | function | ×1 | ×1 | Turns one surface edit into operations. A delete names only the nodes and connections the surface removed, and the C4… | `src/frontend/features/editor/architecture/diagramGraph.ts:156-213` |
| [`fitGraph`](#interface-fitGraph) | function | ×1 | ×1 | Makes every node fit what it shows, once, before anything is drawn: each is at least `minWidth` wide, overlapping… | `src/frontend/features/editor/architecture/diagramGraph.ts:86-137` |
| [`graphFromView`](#interface-graphFromView) | function | ×1 | ×1 | The view as the surface draws it; LikeC4 already applied the saved positions. | `src/frontend/features/editor/architecture/diagramGraph.ts:48-70` |

<a id="interface-DiagramEdge"></a>

**`DiagramEdge`** · `src/frontend/features/editor/architecture/diagramGraph.ts:21-29` · interface · ×4 files · ×6 uses

```ts
export interface DiagramEdge
```

<a id="interface-DiagramNode"></a>

**`DiagramNode`** · `src/frontend/features/editor/architecture/diagramGraph.ts:5-19` · interface · ×4 files · ×16 uses

```ts
export interface DiagramNode
```

<a id="interface-DiagramGraph"></a>

**`DiagramGraph`** · `src/frontend/features/editor/architecture/diagramGraph.ts:31-34` · interface · ×3 files · ×7 uses

```ts
export interface DiagramGraph
```

<a id="interface-isDraft"></a>

**`isDraft`** · `src/frontend/features/editor/architecture/diagramGraph.ts:38` · constant · ×3 files · ×4 uses

```ts
export const isDraft
```

<a id="interface-nextDraftId"></a>

**`nextDraftId`** · `src/frontend/features/editor/architecture/diagramGraph.ts:40-45` · function · ×2 files · ×3 uses

```ts
export function nextDraftId(taken: Iterable<string>): string
```

<a id="interface-diffGraph"></a>

**`diffGraph`** · `src/frontend/features/editor/architecture/diagramGraph.ts:156-213` · function · ×1 files · ×1 uses

```ts
export function diffGraph(before: DiagramGraph, after: DiagramGraph, view: string, kinds: readonly string[]): GraphChange
```

Turns one surface edit into operations. A delete names only the nodes and
connections the surface removed, and the C4 service takes every other use of
them along. A node drawn outside every element goes into the view's scope;
the server knows which.

<a id="interface-fitGraph"></a>

**`fitGraph`** · `src/frontend/features/editor/architecture/diagramGraph.ts:86-137` · function · ×1 files · ×1 uses

```ts
export function fitGraph(nodes: DiagramNode[], minWidth: (node: DiagramNode) => number): DiagramNode[]
```

Makes every node fit what it shows, once, before anything is drawn: each is
at least `minWidth` wide, overlapping siblings are pushed right (with
everything inside them), and each parent grows around its children. Done
innermost first, so a child that grows pushes its siblings and its parent
grows to hold them, all the way up. Nothing ever shrinks, and a layout that
already fits comes back unchanged.

<a id="interface-graphFromView"></a>

**`graphFromView`** · `src/frontend/features/editor/architecture/diagramGraph.ts:48-70` · function · ×1 files · ×1 uses

```ts
export function graphFromView(view: ArchitectureView): DiagramGraph
```

The view as the surface draws it; LikeC4 already applied the saved positions.
