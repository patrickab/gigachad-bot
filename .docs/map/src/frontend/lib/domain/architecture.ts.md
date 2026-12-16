# `src/frontend/lib/domain/architecture.ts`

Wire types for /api/architecture: the LikeC4 workspace the C4 service returns and the operations it accepts. The `.c4`…

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imported by

- [`src/frontend/features/editor/architecture/ArchitectureTree.tsx`](../../features/editor/architecture/ArchitectureTree.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureViewPicker.tsx`](../../features/editor/architecture/ArchitectureViewPicker.tsx.md)
- [`src/frontend/features/editor/architecture/RemoveReferenceDialog.tsx`](../../features/editor/architecture/RemoveReferenceDialog.tsx.md)
- [`src/frontend/features/editor/architecture/diagramGraph.ts`](../../features/editor/architecture/diagramGraph.ts.md)
- [`src/frontend/features/editor/architecture/useArchitectureView.ts`](../../features/editor/architecture/useArchitectureView.ts.md)
- [`src/frontend/features/editor/architecture/useRemoveFromViewOffer.ts`](../../features/editor/architecture/useRemoveFromViewOffer.ts.md)
- [`src/frontend/lib/backend/api/architecture.ts`](../backend/api/architecture.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ArchitectureOperation`](#interface-ArchitectureOperation) | type | ×5 | ×7 |  | `src/frontend/lib/domain/architecture.ts:90-111` |
| [`ArchitectureWorkspace`](#interface-ArchitectureWorkspace) | interface | ×4 | ×15 |  | `src/frontend/lib/domain/architecture.ts:85-88` |
| [`ArchitectureElement`](#interface-ArchitectureElement) | interface | ×2 | ×3 |  | `src/frontend/lib/domain/architecture.ts:6-15` |
| [`ArchitectureView`](#interface-ArchitectureView) | interface | ×2 | ×2 |  | `src/frontend/lib/domain/architecture.ts:41-54` |
| [`ArchitectureTreeEntry`](#interface-ArchitectureTreeEntry) | interface | ×1 | ×3 | How a source file is listed, from what it declares: a system declares one top-level element (`backend/backend.c4`), a… | `src/frontend/lib/domain/architecture.ts:70-76` |
| [`ArchitectureViewNode`](#interface-ArchitectureViewNode) | interface | ×1 | ×1 |  | `src/frontend/lib/domain/architecture.ts:17-28` |
| [`NodePin`](#interface-NodePin) | interface | ×0 | ×0 |  | `src/frontend/lib/domain/architecture.ts:78-83` |

<a id="interface-ArchitectureOperation"></a>

**`ArchitectureOperation`** · `src/frontend/lib/domain/architecture.ts:90-111` · type · ×5 files · ×7 uses

```ts
export type ArchitectureOperation
```

<a id="interface-ArchitectureWorkspace"></a>

**`ArchitectureWorkspace`** · `src/frontend/lib/domain/architecture.ts:85-88` · interface · ×4 files · ×15 uses

```ts
export interface ArchitectureWorkspace
```

<a id="interface-ArchitectureElement"></a>

**`ArchitectureElement`** · `src/frontend/lib/domain/architecture.ts:6-15` · interface · ×2 files · ×3 uses

```ts
export interface ArchitectureElement
```

<a id="interface-ArchitectureView"></a>

**`ArchitectureView`** · `src/frontend/lib/domain/architecture.ts:41-54` · interface · ×2 files · ×2 uses

```ts
export interface ArchitectureView
```

<a id="interface-ArchitectureTreeEntry"></a>

**`ArchitectureTreeEntry`** · `src/frontend/lib/domain/architecture.ts:70-76` · interface · ×1 files · ×3 uses

```ts
export interface ArchitectureTreeEntry
```

How a source file is listed, from what it declares: a system declares one
top-level element (`backend/backend.c4`), a module one element extending
another file's (`backend/api.c4`), a view file only views.

<a id="interface-ArchitectureViewNode"></a>

**`ArchitectureViewNode`** · `src/frontend/lib/domain/architecture.ts:17-28` · interface · ×1 files · ×1 uses

```ts
export interface ArchitectureViewNode
```

<a id="interface-NodePin"></a>

**`NodePin`** · `src/frontend/lib/domain/architecture.ts:78-83` · interface · ×0 files · ×0 uses

```ts
export interface NodePin
```
