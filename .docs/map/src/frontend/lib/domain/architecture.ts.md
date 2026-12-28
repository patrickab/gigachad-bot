# `src/frontend/lib/domain/architecture.ts`

Types of the architecture diagram API: the LikeC4 workspace the frontend reads and the edit operations it may send

Architecture diagrams are written in `.c4` source files, which stay the truth; the diagram editor only proposes changes to them. This file fixes both sides of that exchange: the parsed workspace (elements, views, source file tree) that comes back, and the operations that edit the model, a view or the saved positions.

Consumes:
- The generated API schema types the workspace envelope and its parse errors only; the backend passes the rest of the C4 service's model through untyped

Provides:
- The closed set of edit operations the diagram editor can request from `/api/architecture`
- The role of each source file (system, module, view or plain file) and the view a window opens for it

Invariants:
- Elements, views, edges, tree entries and unreadable layouts are hand-written and must mirror the C4 service: no schema check catches a drift
- A view edge's id is `source->target`, the key its layout is saved under; one edge may merge several relations

Facts:
- A parse error's `line` is zero-based, as LikeC4 reports it
- A view whose saved layout file cannot be read is listed with the reason; it is laid out automatically and takes no positions
- That list is optional, because an older C4 service's answer lacks it
- In a `layout` operation a null entry is a reset: the node returns to LikeC4's placement, the connection becomes straight
- Removing from a view keeps the elements in the model; of these operations only `delete` removes them
- Only a view with `editable` (built from element includes and excludes alone) can take gestures; without `manual` LikeC4 lays it out afresh on every change
- `created` holds one entry per operation: the id of an added element or file view, the path of the file a create operation wrote, null for any other

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imported by

- [`src/frontend/features/editor/architecture/ArchitectureTree.tsx`](../../features/editor/architecture/ArchitectureTree.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureViewPicker.tsx`](../../features/editor/architecture/ArchitectureViewPicker.tsx.md)
- [`src/frontend/features/editor/architecture/RemoveReferenceDialog.tsx`](../../features/editor/architecture/RemoveReferenceDialog.tsx.md)
- [`src/frontend/features/editor/architecture/diagramGraph.ts`](../../features/editor/architecture/diagramGraph.ts.md)
- [`src/frontend/features/editor/architecture/useArchitectureView.ts`](../../features/editor/architecture/useArchitectureView.ts.md)
- [`src/frontend/features/editor/architecture/useRemoveFromViewOffer.ts`](../../features/editor/architecture/useRemoveFromViewOffer.ts.md)
- [`src/frontend/features/mobile/files/ArchitectureFileView.tsx`](../../features/mobile/files/ArchitectureFileView.tsx.md)
- [`src/frontend/features/mobile/files/architectureGeometry.ts`](../../features/mobile/files/architectureGeometry.ts.md)
- [`src/frontend/lib/client/api/architecture.ts`](../client/api/architecture.ts.md)
- [`src/frontend/lib/domain/architecturePaths.ts`](architecturePaths.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ArchitectureOperation`](#interface-ArchitectureOperation) | type | ×5 | ×7 |  | `src/frontend/lib/domain/architecture.ts:100-121` |
| [`ArchitectureWorkspace`](#interface-ArchitectureWorkspace) | type | ×5 | ×13 | `created`: per operation, the element id or new file path it created. | `src/frontend/lib/domain/architecture.ts:95-98` |
| [`ArchitectureView`](#interface-ArchitectureView) | interface | ×3 | ×5 |  | `src/frontend/lib/domain/architecture.ts:41-54` |
| [`ArchitectureViewNode`](#interface-ArchitectureViewNode) | interface | ×3 | ×3 |  | `src/frontend/lib/domain/architecture.ts:17-28` |
| [`ArchitectureElement`](#interface-ArchitectureElement) | interface | ×2 | ×3 |  | `src/frontend/lib/domain/architecture.ts:6-15` |
| [`ArchitectureTreeEntry`](#interface-ArchitectureTreeEntry) | interface | ×2 | ×4 | A listed source file. Its role follows from what it declares: a system one top-level element, a module one element… | `src/frontend/lib/domain/architecture.ts:79-85` |
| [`NodePin`](#interface-NodePin) | interface | ×0 | ×0 |  | `src/frontend/lib/domain/architecture.ts:87-92` |

<a id="interface-ArchitectureOperation"></a>

**`ArchitectureOperation`** · `src/frontend/lib/domain/architecture.ts:100-121` · type · ×5 files · ×7 uses

```ts
export type ArchitectureOperation
```

<a id="interface-ArchitectureWorkspace"></a>

**`ArchitectureWorkspace`** · `src/frontend/lib/domain/architecture.ts:95-98` · type · ×5 files · ×13 uses

```ts
export type ArchitectureWorkspace
```

`created`: per operation, the element id or new file path it created.

<a id="interface-ArchitectureView"></a>

**`ArchitectureView`** · `src/frontend/lib/domain/architecture.ts:41-54` · interface · ×3 files · ×5 uses

```ts
export interface ArchitectureView
```

<a id="interface-ArchitectureViewNode"></a>

**`ArchitectureViewNode`** · `src/frontend/lib/domain/architecture.ts:17-28` · interface · ×3 files · ×3 uses

```ts
export interface ArchitectureViewNode
```

<a id="interface-ArchitectureElement"></a>

**`ArchitectureElement`** · `src/frontend/lib/domain/architecture.ts:6-15` · interface · ×2 files · ×3 uses

```ts
export interface ArchitectureElement
```

<a id="interface-ArchitectureTreeEntry"></a>

**`ArchitectureTreeEntry`** · `src/frontend/lib/domain/architecture.ts:79-85` · interface · ×2 files · ×4 uses

```ts
export interface ArchitectureTreeEntry
```

A listed source file. Its role follows from what it declares: a system one top-level element, a module one element
extending another file's, a view file only views.

<a id="interface-NodePin"></a>

**`NodePin`** · `src/frontend/lib/domain/architecture.ts:87-92` · interface · ×0 files · ×0 uses

```ts
export interface NodePin
```
