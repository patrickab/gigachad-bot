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
- The frame paddings equal those of the C4 service's layout (`src/c4/layout.ts`), which a test compares
- A delete names only what the surface removed: the C4 service removes the other uses, and it decides the scope of a node drawn outside every element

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
| [`DiagramNode`](#interface-DiagramNode) | interface | ×5 | ×22 |  | `src/frontend/features/editor/architecture/diagramGraph.ts:4-19` |
| [`DiagramGraph`](#interface-DiagramGraph) | interface | ×4 | ×11 |  | `src/frontend/features/editor/architecture/diagramGraph.ts:31-34` |
| [`isDraft`](#interface-isDraft) | constant | ×3 | ×7 |  | `src/frontend/features/editor/architecture/diagramGraph.ts:38` |
| [`isBeingCreated`](#interface-isBeingCreated) | constant | ×2 | ×2 | Whether the write that creates the node's element is under way; no further change to the node is written until it ends. | `src/frontend/features/editor/architecture/diagramGraph.ts:40` |
| [`nextDraftId`](#interface-nextDraftId) | function | ×2 | ×3 |  | `src/frontend/features/editor/architecture/diagramGraph.ts:42-47` |
| [`diffGraph`](#interface-diffGraph) | function | ×1 | ×1 | The operations that turn `before` into `after`. A delete names only what was removed, not the other uses of it in the… | `src/frontend/features/editor/architecture/diagramGraph.ts:107-165` |
| [`graphFromView`](#interface-graphFromView) | function | ×1 | ×1 |  | `src/frontend/features/editor/architecture/diagramGraph.ts:49-71` |
| [`growFrames`](#interface-growFrames) | function | ×1 | ×1 | Grows each frame on the sides where a child lies outside it. Every other node comes back as the same object. | `src/frontend/features/editor/architecture/diagramGraph.ts:79-91` |
| [`FRAME_PADDING`](#interface-FRAME_PADDING) | constant | ×0 | ×0 | Room a frame that grows keeps around its children, equal to `COMPOUND_PADDING` of src/c4/layout.ts, which a test… | `src/frontend/features/editor/architecture/diagramGraph.ts:74` |
| [`FRAME_TITLE`](#interface-FRAME_TITLE) | constant | ×0 | ×0 | The same above them, for the frame's title: `COMPOUND_TITLE`. | `src/frontend/features/editor/architecture/diagramGraph.ts:76` |

<a id="interface-DiagramEdge"></a>

**`DiagramEdge`** · `src/frontend/features/editor/architecture/diagramGraph.ts:21-29` · interface · ×5 files · ×7 uses

```ts
export interface DiagramEdge
```

<a id="interface-DiagramNode"></a>

**`DiagramNode`** · `src/frontend/features/editor/architecture/diagramGraph.ts:4-19` · interface · ×5 files · ×22 uses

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

Whether the write that creates the node's element is under way; no further change to the node is written until it ends.

<a id="interface-nextDraftId"></a>

**`nextDraftId`** · `src/frontend/features/editor/architecture/diagramGraph.ts:42-47` · function · ×2 files · ×3 uses

```ts
export function nextDraftId(taken: Iterable<string>): string
```

<a id="interface-diffGraph"></a>

**`diffGraph`** · `src/frontend/features/editor/architecture/diagramGraph.ts:107-165` · function · ×1 files · ×1 uses

```ts
export function diffGraph(before: DiagramGraph, after: DiagramGraph, view: string, kinds: readonly string[]): GraphChange
```

The operations that turn `before` into `after`. A delete names only what was removed, not the other uses of it in the model.

<a id="interface-graphFromView"></a>

**`graphFromView`** · `src/frontend/features/editor/architecture/diagramGraph.ts:49-71` · function · ×1 files · ×1 uses

```ts
export function graphFromView(view: ArchitectureView): DiagramGraph
```

<a id="interface-growFrames"></a>

**`growFrames`** · `src/frontend/features/editor/architecture/diagramGraph.ts:79-91` · function · ×1 files · ×1 uses

```ts
export function growFrames(nodes: DiagramNode[]): DiagramNode[]
```

Grows each frame on the sides where a child lies outside it. Every other node comes back as the same object.

<a id="interface-FRAME_PADDING"></a>

**`FRAME_PADDING`** · `src/frontend/features/editor/architecture/diagramGraph.ts:74` · constant · ×0 files · ×0 uses

```ts
export const FRAME_PADDING
```

Room a frame that grows keeps around its children, equal to `COMPOUND_PADDING` of src/c4/layout.ts, which a test compares.

<a id="interface-FRAME_TITLE"></a>

**`FRAME_TITLE`** · `src/frontend/features/editor/architecture/diagramGraph.ts:76` · constant · ×0 files · ×0 uses

```ts
export const FRAME_TITLE
```

The same above them, for the frame's title: `COMPOUND_TITLE`.
