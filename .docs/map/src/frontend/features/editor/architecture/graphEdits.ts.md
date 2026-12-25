# `src/frontend/features/editor/architecture/graphEdits.ts`

Pure functions for the architecture diagram's edits: patch, duplicate, find a node's place or parent, end a drag.

Consumes:
- Card patches and dragged nodes in React Flow's form, positioned relative to their parent

Provides:
- New node lists with absolute positions; the input is never changed
- The innermost element under a point, which decides where a drawn or dropped node belongs
- A place for a new card that overlaps no node, inside the visible part of the diagram while there is room
- The one rule, shared by drawing and copying, that a saved view takes no new node outside every element
- Which element replaced each saved draft between two graphs

Invariants:
- The search for the enclosing box reads nesting depth and subtrees from element ids, which are dotted full names; the end of a drag follows the nodes' parent links instead
- Children of a dragged node are shifted along, because the graph stores absolute positions

Facts:
- A saved draft is matched to a new non-draft node by equal position and size
- Only a single dragged node that frames nothing changes parent on drop; groups and frames only move
- Drawing may nest into any element, dropping only into one that already frames others
- Frames are skipped when duplicating, since a copy would not contain their children
- Copies are drafts that keep the source's title, so the copy of a titled card becomes a new element in the model and the copy of an untitled draft stays a draft
- The free place also avoids frames, so a card put there covers nothing and lies in no element

## Directory

- [`src/frontend/features/editor/architecture/`](../architecture.md)

## Imports

- [`src/frontend/features/editor/architecture/architectureFlow.ts`](architectureFlow.ts.md)
- [`src/frontend/features/editor/architecture/diagramGraph.ts`](diagramGraph.ts.md)
- [`src/frontend/lib/domain/edgeRouting.ts`](../../../lib/domain/edgeRouting.ts.md)

## Imported by

- [`src/frontend/features/editor/architecture/ArchitectureDiagramSurface.tsx`](ArchitectureDiagramSurface.tsx.md)
- [`src/frontend/features/editor/architecture/useNodeClipboard.ts`](useNodeClipboard.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`takesNewNode`](#interface-takesNewNode) | function | ×2 | ×2 | Whether a new node may go into `parent`: a view without its own canvas element (a saved view) takes none outside every… | `src/frontend/features/editor/architecture/graphEdits.ts:25-27` |
| [`duplicateNodes`](#interface-duplicateNodes) | function | ×1 | ×1 | Clones `candidates` as titled drafts, so each copy becomes a new element, offset diagonally so the copies read as new… | `src/frontend/features/editor/architecture/graphEdits.ts:50-60` |
| [`freePlace`](#interface-freePlace) | function | ×1 | ×1 | Where a new card of that size overlaps no node: as much inside `view` as possible, then as near its middle as possible.… | `src/frontend/features/editor/architecture/graphEdits.ts:85-106` |
| [`innermostNode`](#interface-innermostNode) | function | ×1 | ×1 | The deepest node whose box holds the point: where a drawn or dropped node belongs. Drawing may nest into any element (a… | `src/frontend/features/editor/architecture/graphEdits.ts:68-76` |
| [`patchNode`](#interface-patchNode) | function | ×1 | ×1 | Applies a card's patch, turning its parent-relative position into an absolute one. | `src/frontend/features/editor/architecture/graphEdits.ts:15-22` |
| [`savedDraftIds`](#interface-savedDraftIds) | function | ×1 | ×1 | Which element replaced each draft that was saved between two graphs: the new node with the draft's place and size. | `src/frontend/features/editor/architecture/graphEdits.ts:30-42` |
| [`settleDrag`](#interface-settleDrag) | function | ×1 | ×1 | Snaps every dragged node, carries nested nodes along (React Flow moves them relative to their parent; the graph stores… | `src/frontend/features/editor/architecture/graphEdits.ts:113-148` |
| [`DraggedNode`](#interface-DraggedNode) | interface | ×0 | ×0 | A node as React Flow reports it at the end of a drag: positioned relative to its parent. | `src/frontend/features/editor/architecture/graphEdits.ts:8-12` |

<a id="interface-takesNewNode"></a>

**`takesNewNode`** · `src/frontend/features/editor/architecture/graphEdits.ts:25-27` · function · ×2 files · ×2 uses

```ts
export function takesNewNode(parent: string | null, topLevelDrawing: boolean): boolean
```

Whether a new node may go into `parent`: a view without its own canvas element (a saved view) takes none outside every element.

<a id="interface-duplicateNodes"></a>

**`duplicateNodes`** · `src/frontend/features/editor/architecture/graphEdits.ts:50-60` · function · ×1 files · ×1 uses

```ts
export function duplicateNodes(candidates: readonly DiagramNode[], occupied: Iterable<string>): DiagramNode[]
```

Clones `candidates` as titled drafts, so each copy becomes a new element,
offset diagonally so the copies read as new objects rather than sitting
exactly on their sources. Ids avoid `occupied` and each other.
Compounds are skipped: copying one would not copy what it contains.

<a id="interface-freePlace"></a>

**`freePlace`** · `src/frontend/features/editor/architecture/graphEdits.ts:85-106` · function · ×1 files · ×1 uses

```ts
export function freePlace(nodes: readonly DiagramNode[], { width, height }: { width: number, height: number }, view: Rect): Point
```

Where a new card of that size overlaps no node: as much inside `view` as possible, then as near its middle as possible.
Such a place is in the middle, at a neighbour's gap or at the view's edge on each axis, so only these are tried.

<a id="interface-innermostNode"></a>

**`innermostNode`** · `src/frontend/features/editor/architecture/graphEdits.ts:68-76` · function · ×1 files · ×1 uses

```ts
export function innermostNode(nodes: readonly DiagramNode[], x: number, y: number, excluded: ReadonlySet<string>, compoundsOnly: boolean): string | null
```

The deepest node whose box holds the point: where a drawn or dropped node
belongs. Drawing may nest into any element (a leaf then becomes a parent),
dropping only into one that already frames others. Ids are element FQNs, so
nesting depth is the FQN's length, and `excluded` drops a node's own subtree.

<a id="interface-patchNode"></a>

**`patchNode`** · `src/frontend/features/editor/architecture/graphEdits.ts:15-22` · function · ×1 files · ×1 uses

```ts
export function patchNode(nodes: readonly DiagramNode[], id: string, patch: NodePatch): DiagramNode[]
```

Applies a card's patch, turning its parent-relative position into an absolute one.

<a id="interface-savedDraftIds"></a>

**`savedDraftIds`** · `src/frontend/features/editor/architecture/graphEdits.ts:30-42` · function · ×1 files · ×1 uses

```ts
export function savedDraftIds(before: readonly DiagramNode[], after: readonly DiagramNode[]): Map<string, string>
```

Which element replaced each draft that was saved between two graphs: the new node with the draft's place and size.

<a id="interface-settleDrag"></a>

**`settleDrag`** · `src/frontend/features/editor/architecture/graphEdits.ts:113-148` · function · ×1 files · ×1 uses

```ts
export function settleDrag(nodes: readonly DiagramNode[], dragged: readonly DraggedNode[]): DiagramNode[]
```

Snaps every dragged node, carries nested nodes along (React Flow moves them
relative to their parent; the graph stores absolute positions), and a
single node dropped into a different compound moves into that element.

<a id="interface-DraggedNode"></a>

**`DraggedNode`** · `src/frontend/features/editor/architecture/graphEdits.ts:8-12` · interface · ×0 files · ×0 uses

```ts
export interface DraggedNode
```

A node as React Flow reports it at the end of a drag: positioned relative to its parent.
