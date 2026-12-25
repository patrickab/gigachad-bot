# `src/frontend/features/editor/architecture/diagramGraph.ts`

Defines the graph the architecture editor edits and translates it to and from the LikeC4 model.

The diagram works on plain boxes and connections, while the project's architecture is LikeC4 source that the editor changes through the server. This file turns a parsed view into a graph, grows frames around children that lie outside them, and turns the difference between two graphs into operations for the server's C4 service.

Consumes:
- Views and the operation vocabulary shared with the C4 service

Provides:
- A list of operations for one edit, or a reason why the model cannot express it
- A graph drawn at the positions and sizes the server answered, except for a frame with a child outside it
- Draft ids that never collide with an element, since LikeC4 ids cannot contain `~`
- The test whether a draft is being created (it has a title), which the surface and card use to hold it still

Invariants:
- All positions are absolute, also for nested nodes
- No card is moved or resized for its text, and siblings may overlap: diagrams open as they were saved
- Growing frames returns untouched nodes as the same objects so nothing downstream sees a change
- A rejected edit yields no operations at all, not a partial set
- The layout operation comes last, after the operations that create, move or delete elements

Facts:
- A draft that already had a title before the edit is being created by an earlier write: it yields no operation, or the element would exist twice. A text edit of it before the server answers is therefore not saved
- A drawn node stays a local draft until it has a title; only then does it become an element
- Reparenting keeps the element's name, so its layout is written under the id it will have afterwards
- A connection that merges several relationships cannot be relabelled in the diagram, and a draft cannot be connected
- A node's parent is the box around it in this view, which can differ from its parent in the model
- The frame paddings mirror the C4 service's own layout

## Directory

- [`src/frontend/features/editor/architecture/`](../architecture.md)

## Imports

- [`src/frontend/lib/domain/architecture.ts`](../../../lib/domain/architecture.ts.md)

## Imported by

- [`src/frontend/features/editor/architecture/ArchitectureDetails.tsx`](ArchitectureDetails.tsx.md)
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
| [`DiagramEdge`](#interface-DiagramEdge) | interface | ×5 | ×7 |  | `src/frontend/features/editor/architecture/diagramGraph.ts:21-29` |
| [`DiagramNode`](#interface-DiagramNode) | interface | ×5 | ×20 |  | `src/frontend/features/editor/architecture/diagramGraph.ts:5-19` |
| [`DiagramGraph`](#interface-DiagramGraph) | interface | ×4 | ×11 |  | `src/frontend/features/editor/architecture/diagramGraph.ts:31-34` |
| [`isDraft`](#interface-isDraft) | constant | ×3 | ×7 |  | `src/frontend/features/editor/architecture/diagramGraph.ts:38` |
| [`isBeingCreated`](#interface-isBeingCreated) | constant | ×2 | ×2 | A titled draft: the write that creates its element is under way, so `diffGraph` writes no further change to it. | `src/frontend/features/editor/architecture/diagramGraph.ts:40` |
| [`nextDraftId`](#interface-nextDraftId) | function | ×2 | ×3 |  | `src/frontend/features/editor/architecture/diagramGraph.ts:42-47` |
| [`diffGraph`](#interface-diffGraph) | function | ×1 | ×1 | Turns one surface edit into operations. A delete names only the nodes and connections the surface removed, and the C4… | `src/frontend/features/editor/architecture/diagramGraph.ts:114-173` |
| [`graphFromView`](#interface-graphFromView) | function | ×1 | ×1 | The view as the surface draws it; LikeC4 already applied the saved positions. | `src/frontend/features/editor/architecture/diagramGraph.ts:50-72` |
| [`growFrames`](#interface-growFrames) | function | ×1 | ×1 | Grows each frame on the sides where a child lies outside it, innermost first. Every other node is drawn as saved, and… | `src/frontend/features/editor/architecture/diagramGraph.ts:81-93` |

<a id="interface-DiagramEdge"></a>

**`DiagramEdge`** · `src/frontend/features/editor/architecture/diagramGraph.ts:21-29` · interface · ×5 files · ×7 uses

```ts
export interface DiagramEdge
```

<a id="interface-DiagramNode"></a>

**`DiagramNode`** · `src/frontend/features/editor/architecture/diagramGraph.ts:5-19` · interface · ×5 files · ×20 uses

```ts
export interface DiagramNode
```

<a id="interface-DiagramGraph"></a>

**`DiagramGraph`** · `src/frontend/features/editor/architecture/diagramGraph.ts:31-34` · interface · ×4 files · ×11 uses

```ts
export interface DiagramGraph
```

<a id="interface-isDraft"></a>

**`isDraft`** · `src/frontend/features/editor/architecture/diagramGraph.ts:38` · constant · ×3 files · ×7 uses

```ts
export const isDraft
```

<a id="interface-isBeingCreated"></a>

**`isBeingCreated`** · `src/frontend/features/editor/architecture/diagramGraph.ts:40` · constant · ×2 files · ×2 uses

```ts
export const isBeingCreated
```

A titled draft: the write that creates its element is under way, so `diffGraph` writes no further change to it.

<a id="interface-nextDraftId"></a>

**`nextDraftId`** · `src/frontend/features/editor/architecture/diagramGraph.ts:42-47` · function · ×2 files · ×3 uses

```ts
export function nextDraftId(taken: Iterable<string>): string
```

<a id="interface-diffGraph"></a>

**`diffGraph`** · `src/frontend/features/editor/architecture/diagramGraph.ts:114-173` · function · ×1 files · ×1 uses

```ts
export function diffGraph(before: DiagramGraph, after: DiagramGraph, view: string, kinds: readonly string[]): GraphChange
```

Turns one surface edit into operations. A delete names only the nodes and
connections the surface removed, and the C4 service takes every other use of
them along. A node drawn outside every element goes into the view's scope;
the server knows which.

<a id="interface-graphFromView"></a>

**`graphFromView`** · `src/frontend/features/editor/architecture/diagramGraph.ts:50-72` · function · ×1 files · ×1 uses

```ts
export function graphFromView(view: ArchitectureView): DiagramGraph
```

The view as the surface draws it; LikeC4 already applied the saved positions.

<a id="interface-growFrames"></a>

**`growFrames`** · `src/frontend/features/editor/architecture/diagramGraph.ts:81-93` · function · ×1 files · ×1 uses

```ts
export function growFrames(nodes: DiagramNode[]): DiagramNode[]
```

Grows each frame on the sides where a child lies outside it, innermost first.
Every other node is drawn as saved, and comes back as the same object.
