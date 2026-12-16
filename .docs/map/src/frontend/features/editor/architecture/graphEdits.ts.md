# `src/frontend/features/editor/architecture/graphEdits.ts`

Pure edits the architecture surface applies to its graph: each takes the graph's nodes and returns the new list, with…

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
| [`duplicateNodes`](#interface-duplicateNodes) | function | ×1 | ×2 | Clones `candidates` as titled drafts, so each copy becomes a new element, offset diagonally so the copies read as new… | `src/frontend/features/editor/architecture/graphEdits.ts:30-40` |
| [`innermostNode`](#interface-innermostNode) | function | ×1 | ×1 | The deepest node whose box holds the point: where a drawn or dropped node belongs. Drawing may nest into any element (a… | `src/frontend/features/editor/architecture/graphEdits.ts:48-56` |
| [`patchNode`](#interface-patchNode) | function | ×1 | ×1 | Applies a card's patch, turning its parent-relative position into an absolute one. | `src/frontend/features/editor/architecture/graphEdits.ts:15-22` |
| [`settleDrag`](#interface-settleDrag) | function | ×1 | ×1 | Snaps every dragged node, carries nested nodes along (React Flow moves them relative to their parent; the graph stores… | `src/frontend/features/editor/architecture/graphEdits.ts:63-98` |
| [`DraggedNode`](#interface-DraggedNode) | interface | ×0 | ×0 | A node as React Flow reports it at the end of a drag: positioned relative to its parent. | `src/frontend/features/editor/architecture/graphEdits.ts:8-12` |

<a id="interface-duplicateNodes"></a>

**`duplicateNodes`** · `src/frontend/features/editor/architecture/graphEdits.ts:30-40` · function · ×1 files · ×2 uses

```ts
export function duplicateNodes(candidates: readonly DiagramNode[], occupied: Iterable<string>): DiagramNode[]
```

Clones `candidates` as titled drafts, so each copy becomes a new element,
offset diagonally so the copies read as new objects rather than sitting
exactly on their sources. Ids avoid `occupied` and each other.
Compounds are skipped: copying one would not copy what it contains.

<a id="interface-innermostNode"></a>

**`innermostNode`** · `src/frontend/features/editor/architecture/graphEdits.ts:48-56` · function · ×1 files · ×1 uses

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

<a id="interface-settleDrag"></a>

**`settleDrag`** · `src/frontend/features/editor/architecture/graphEdits.ts:63-98` · function · ×1 files · ×1 uses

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
