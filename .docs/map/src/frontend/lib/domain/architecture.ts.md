# `src/frontend/lib/domain/architecture.ts`

Wire types for /api/architecture: the LikeC4 workspace the C4 service returns and the operations it accepts. The `.c4`…

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imports

- [`src/frontend/lib/client/generated/openapi.ts`](../client/generated/openapi.ts.md)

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
| [`ArchitectureOperation`](#interface-ArchitectureOperation) | type | ×5 | ×7 |  | `src/frontend/lib/domain/architecture.ts:97-118` |
| [`ArchitectureWorkspace`](#interface-ArchitectureWorkspace) | type | ×5 | ×13 | `created`: per operation, the element id or new file path it created; the backend always sends it. | `src/frontend/lib/domain/architecture.ts:92-95` |
| [`ArchitectureView`](#interface-ArchitectureView) | interface | ×3 | ×5 |  | `src/frontend/lib/domain/architecture.ts:46-59` |
| [`ArchitectureViewNode`](#interface-ArchitectureViewNode) | interface | ×3 | ×3 |  | `src/frontend/lib/domain/architecture.ts:22-33` |
| [`ArchitectureElement`](#interface-ArchitectureElement) | interface | ×2 | ×3 |  | `src/frontend/lib/domain/architecture.ts:11-20` |
| [`ArchitectureTreeEntry`](#interface-ArchitectureTreeEntry) | interface | ×2 | ×4 | How a source file is listed, from what it declares: a system declares one top-level element (`backend/backend.c4`), a… | `src/frontend/lib/domain/architecture.ts:76-82` |
| [`NodePin`](#interface-NodePin) | interface | ×0 | ×0 |  | `src/frontend/lib/domain/architecture.ts:84-89` |

<a id="interface-ArchitectureOperation"></a>

**`ArchitectureOperation`** · `src/frontend/lib/domain/architecture.ts:97-118` · type · ×5 files · ×7 uses

```ts
export type ArchitectureOperation
```

<a id="interface-ArchitectureWorkspace"></a>

**`ArchitectureWorkspace`** · `src/frontend/lib/domain/architecture.ts:92-95` · type · ×5 files · ×13 uses

```ts
export type ArchitectureWorkspace
```

`created`: per operation, the element id or new file path it created; the backend always sends it.

<a id="interface-ArchitectureView"></a>

**`ArchitectureView`** · `src/frontend/lib/domain/architecture.ts:46-59` · interface · ×3 files · ×5 uses

```ts
export interface ArchitectureView
```

<a id="interface-ArchitectureViewNode"></a>

**`ArchitectureViewNode`** · `src/frontend/lib/domain/architecture.ts:22-33` · interface · ×3 files · ×3 uses

```ts
export interface ArchitectureViewNode
```

<a id="interface-ArchitectureElement"></a>

**`ArchitectureElement`** · `src/frontend/lib/domain/architecture.ts:11-20` · interface · ×2 files · ×3 uses

```ts
export interface ArchitectureElement
```

<a id="interface-ArchitectureTreeEntry"></a>

**`ArchitectureTreeEntry`** · `src/frontend/lib/domain/architecture.ts:76-82` · interface · ×2 files · ×4 uses

```ts
export interface ArchitectureTreeEntry
```

How a source file is listed, from what it declares: a system declares one
top-level element (`backend/backend.c4`), a module one element extending
another file's (`backend/api.c4`), a view file only views.

<a id="interface-NodePin"></a>

**`NodePin`** · `src/frontend/lib/domain/architecture.ts:84-89` · interface · ×0 files · ×0 uses

```ts
export interface NodePin
```
