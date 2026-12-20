# `src/frontend/lib/domain/architecturePaths.ts`

Any `.c4` source in a project's workspace, nested folders included: `graph/<slug>/backend/api.c4`.

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imported by

- [`src/frontend/features/chat/useProjectDocuments.ts`](../../features/chat/useProjectDocuments.ts.md)
- [`src/frontend/features/editor/DocumentEditor.tsx`](../../features/editor/DocumentEditor.tsx.md)
- [`src/frontend/features/editor/TextDocumentEditor.tsx`](../../features/editor/TextDocumentEditor.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureWindow.tsx`](../../features/editor/architecture/ArchitectureWindow.tsx.md)
- [`src/frontend/features/editor/canvas/useCanvasView.ts`](../../features/editor/canvas/useCanvasView.ts.md)
- [`src/frontend/features/navigation/useWorkspaceDocuments.ts`](../../features/navigation/useWorkspaceDocuments.ts.md)
- [`src/frontend/features/navigation/workspaceTree.ts`](../../features/navigation/workspaceTree.ts.md)
- [`src/frontend/lib/client/api/references.ts`](../client/api/references.ts.md)
- [`src/frontend/lib/client/state/resources.ts`](../client/state/resources.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`isArchitecturePath`](#interface-isArchitecturePath) | constant | ×7 | ×9 | Any `.c4` source in a project's workspace, nested folders included: `graph/&lt;slug>/backend/api.c4`. | `src/frontend/lib/domain/architecturePaths.ts:2` |
| [`architectureSlug`](#interface-architectureSlug) | constant | ×5 | ×5 | `graph/&lt;slug>/backend/api.c4` -> `&lt;slug>`. | `src/frontend/lib/domain/architecturePaths.ts:4` |
| [`architectureSource`](#interface-architectureSource) | constant | ×4 | ×4 | `graph/&lt;slug>/backend/api.c4` -> `backend/api.c4`, the path inside the workspace. | `src/frontend/lib/domain/architecturePaths.ts:6` |

<a id="interface-isArchitecturePath"></a>

**`isArchitecturePath`** · `src/frontend/lib/domain/architecturePaths.ts:2` · constant · ×7 files · ×9 uses

```ts
export const isArchitecturePath
```

Any `.c4` source in a project's workspace, nested folders included: `graph/<slug>/backend/api.c4`.

<a id="interface-architectureSlug"></a>

**`architectureSlug`** · `src/frontend/lib/domain/architecturePaths.ts:4` · constant · ×5 files · ×5 uses

```ts
export const architectureSlug
```

`graph/<slug>/backend/api.c4` -> `<slug>`.

<a id="interface-architectureSource"></a>

**`architectureSource`** · `src/frontend/lib/domain/architecturePaths.ts:6` · constant · ×4 files · ×4 uses

```ts
export const architectureSource
```

`graph/<slug>/backend/api.c4` -> `backend/api.c4`, the path inside the workspace.
