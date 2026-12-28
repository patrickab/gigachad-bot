# `src/frontend/features/editor/architecture/graphEdits.ts`

Pure functions for the architecture diagram's edits: patch, duplicate, find a node's place or parent, end a drag.

Consumes:
- Card patches and dragged nodes in React Flow's form, positioned relative to their parent

Provides:
- New node lists with absolute positions; the input is never changed
- The innermost saved element under a point, which decides where a drawn or dropped node belongs
- A place for a new card that overlaps no node, inside the visible part of the diagram while there is room
- The one rule, shared by drawing and copying, that a saved view takes no new node outside every element
- Which element replaced each saved draft between two graphs

Invariants:
- The search for the enclosing box reads nesting depth from element ids, which are dotted full names; the end of a drag follows the nodes' parent links instead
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
| [`takesNewNode`](#interface-takesNewNode) | function | ×2 | ×2 |  | `src/frontend/features/editor/architecture/graphEdits.ts:22-24` |
| [`duplicateNodes`](#interface-duplicateNodes) | function | ×1 | ×1 | Copies of the `candidates` as titled drafts, a little below and to the right; frames are left out, as their contents… | `src/frontend/features/editor/architecture/graphEdits.ts:42-52` |
| [`elementToDrawIn`](#interface-elementToDrawIn) | function | ×1 | ×1 | Id of the innermost saved element whose card holds the point. | `src/frontend/features/editor/architecture/graphEdits.ts:61-64` |
| [`freePlace`](#interface-freePlace) | function | ×1 | ×1 | Where a new card of that size overlaps no node: as much inside `view` as possible, then as near its middle as possible. | `src/frontend/features/editor/architecture/graphEdits.ts:72-94` |
| [`patchNode`](#interface-patchNode) | function | ×1 | ×1 |  | `src/frontend/features/editor/architecture/graphEdits.ts:13-20` |
| [`savedDraftIds`](#interface-savedDraftIds) | function | ×1 | ×1 | The element id of each draft that was saved between two graphs, recognised by its place and size. | `src/frontend/features/editor/architecture/graphEdits.ts:27-39` |
| [`settleDrag`](#interface-settleDrag) | function | ×1 | ×1 | The nodes after a drag: the dragged ones on the grid, nested ones carried along, and a single card dropped into another… | `src/frontend/features/editor/architecture/graphEdits.ts:97-132` |
| [`DraggedNode`](#interface-DraggedNode) | interface | ×0 | ×0 |  | `src/frontend/features/editor/architecture/graphEdits.ts:6-11` |

<a id="interface-takesNewNode"></a>

**`takesNewNode`** · `src/frontend/features/editor/architecture/graphEdits.ts:22-24` · function · ×2 files · ×2 uses

```ts
export function takesNewNode(parent: string | null, topLevelDrawing: boolean): boolean
```

<a id="interface-duplicateNodes"></a>

**`duplicateNodes`** · `src/frontend/features/editor/architecture/graphEdits.ts:42-52` · function · ×1 files · ×1 uses

```ts
export function duplicateNodes(candidates: readonly DiagramNode[], occupiedIds: Iterable<string>): DiagramNode[]
```

Copies of the `candidates` as titled drafts, a little below and to the right; frames are left out, as their contents would not come along.

<a id="interface-elementToDrawIn"></a>

**`elementToDrawIn`** · `src/frontend/features/editor/architecture/graphEdits.ts:61-64` · function · ×1 files · ×1 uses

```ts
export function elementToDrawIn(nodes: readonly DiagramNode[], point: Point): string | null
```

Id of the innermost saved element whose card holds the point.

<a id="interface-freePlace"></a>

**`freePlace`** · `src/frontend/features/editor/architecture/graphEdits.ts:72-94` · function · ×1 files · ×1 uses

```ts
export function freePlace(nodes: readonly DiagramNode[], { width, height }: { width: number, height: number }, view: Rect): Point
```

Where a new card of that size overlaps no node: as much inside `view` as possible, then as near its middle as possible.

<a id="interface-patchNode"></a>

**`patchNode`** · `src/frontend/features/editor/architecture/graphEdits.ts:13-20` · function · ×1 files · ×1 uses

```ts
export function patchNode(nodes: readonly DiagramNode[], id: string, patch: NodePatch): DiagramNode[]
```

<a id="interface-savedDraftIds"></a>

**`savedDraftIds`** · `src/frontend/features/editor/architecture/graphEdits.ts:27-39` · function · ×1 files · ×1 uses

```ts
export function savedDraftIds(before: readonly DiagramNode[], after: readonly DiagramNode[]): Map<string, string>
```

The element id of each draft that was saved between two graphs, recognised by its place and size.

<a id="interface-settleDrag"></a>

**`settleDrag`** · `src/frontend/features/editor/architecture/graphEdits.ts:97-132` · function · ×1 files · ×1 uses

```ts
export function settleDrag(nodes: readonly DiagramNode[], dragged: readonly DraggedNode[]): DiagramNode[]
```

The nodes after a drag: the dragged ones on the grid, nested ones carried along, and a single card dropped into another frame moved into that element.

<a id="interface-DraggedNode"></a>

**`DraggedNode`** · `src/frontend/features/editor/architecture/graphEdits.ts:6-11` · interface · ×0 files · ×0 uses

```ts
export interface DraggedNode
```
