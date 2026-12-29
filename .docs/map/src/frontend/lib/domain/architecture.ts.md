# `src/frontend/lib/domain/architecture.ts`

Types of the architecture diagram API: the LikeC4 workspace the frontend reads and the edit operations it may send

Architecture diagrams are written in `.c4` source files, which stay the truth; the diagram editor only proposes changes to them. This file gives the frontend's names to both sides of that exchange, taken from the diagram service's own types in `src/c4/wire.ts`.

Consumes:
- The diagram service's wire types (`c4/wire`, types only) for the model's content and the edit operations
- The generated API schema types for the workspace envelope; the backend passes the model on untyped apart from its parse errors

Provides:
- The edit operations the diagram editor can request from `/api/architecture`: all of the service's except `pruneDangling`, which the backend sends itself
- The workspace as the frontend reads it: the backend's envelope with the service's model, `created` always present

Invariants:
- The shapes of the model and the operations are changed in src/c4/wire.ts, not here; no runtime check compares an answer with them

Facts:
- `created` holds one entry per operation: the id of an added element or file view, the path of the file a create operation wrote, null for any other

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imports

- [`src/c4/wire.ts`](../../../c4/wire.ts.md)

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
| [`ArchitectureOperation`](#interface-ArchitectureOperation) | type | ×5 | ×7 |  | `src/frontend/lib/domain/architecture.ts:21` |
| [`ArchitectureWorkspace`](#interface-ArchitectureWorkspace) | type | ×5 | ×13 | `created`: per operation, the element id or new file path it created. | `src/frontend/lib/domain/architecture.ts:16-19` |
| [`ArchitectureView`](../../../c4/wire.ts.md#interface-ViewPayload) | re-export | ×3 | ×5 | from src/c4/wire.ts | `src/frontend/lib/domain/architecture.ts:9` |
| [`ArchitectureViewNode`](../../../c4/wire.ts.md#interface-NodePayload) | re-export | ×3 | ×3 | from src/c4/wire.ts | `src/frontend/lib/domain/architecture.ts:7` |
| [`ArchitectureElement`](../../../c4/wire.ts.md#interface-ElementPayload) | re-export | ×2 | ×3 | from src/c4/wire.ts | `src/frontend/lib/domain/architecture.ts:6` |
| [`ArchitectureTreeEntry`](../../../c4/wire.ts.md#interface-TreeEntry) | re-export | ×2 | ×4 | from src/c4/wire.ts | `src/frontend/lib/domain/architecture.ts:8` |

<a id="interface-ArchitectureOperation"></a>

**`ArchitectureOperation`** · `src/frontend/lib/domain/architecture.ts:21` · type · ×5 files · ×7 uses

```ts
export type ArchitectureOperation
```

<a id="interface-ArchitectureWorkspace"></a>

**`ArchitectureWorkspace`** · `src/frontend/lib/domain/architecture.ts:16-19` · type · ×5 files · ×13 uses

```ts
export type ArchitectureWorkspace
```

`created`: per operation, the element id or new file path it created.

<a id="interface-ArchitectureView"></a>

**`ArchitectureView`** · `src/frontend/lib/domain/architecture.ts:9` · re-export · ×3 files · ×5 uses

Defined in [`src/c4/wire.ts`](../../../c4/wire.ts.md#interface-ViewPayload)

<a id="interface-ArchitectureViewNode"></a>

**`ArchitectureViewNode`** · `src/frontend/lib/domain/architecture.ts:7` · re-export · ×3 files · ×3 uses

Defined in [`src/c4/wire.ts`](../../../c4/wire.ts.md#interface-NodePayload)

<a id="interface-ArchitectureElement"></a>

**`ArchitectureElement`** · `src/frontend/lib/domain/architecture.ts:6` · re-export · ×2 files · ×3 uses

Defined in [`src/c4/wire.ts`](../../../c4/wire.ts.md#interface-ElementPayload)

<a id="interface-ArchitectureTreeEntry"></a>

**`ArchitectureTreeEntry`** · `src/frontend/lib/domain/architecture.ts:8` · re-export · ×2 files · ×4 uses

Defined in [`src/c4/wire.ts`](../../../c4/wire.ts.md#interface-TreeEntry)
