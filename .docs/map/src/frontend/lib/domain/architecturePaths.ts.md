# `src/frontend/lib/domain/architecturePaths.ts`

Recognises and splits architecture file paths, and picks the diagram a window opens by default

An architecture source is addressed as `graph/<project slug>/<source>.c4`. The desktop window and the phone view share these rules so that both fall back to the same diagram.

Consumes:
- The workspace's source tree entries with their role and view

Provides:
- One default for a window opened without a file: the first system, else the first entry that has a view

Invariants:
- A path counts as architecture only below `graph/<slug>/` with the `.c4` extension; nested folders are allowed

Facts:
- The slug and source helpers do not validate: a path of another shape yields a wrong or empty part, so check the path first
- The default entry is undefined for a tree without a system and without any view

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imports

- [`src/frontend/lib/domain/architecture.ts`](architecture.ts.md)

## Imported by

- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/features/chat/useProjectDocuments.ts`](../../features/chat/useProjectDocuments.ts.md)
- [`src/frontend/features/editor/DocumentEditor.tsx`](../../features/editor/DocumentEditor.tsx.md)
- [`src/frontend/features/editor/TextDocumentEditor.tsx`](../../features/editor/TextDocumentEditor.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureWindow.tsx`](../../features/editor/architecture/ArchitectureWindow.tsx.md)
- [`src/frontend/features/editor/snapViews.tsx`](../../features/editor/snapViews.tsx.md)
- [`src/frontend/features/mobile/files/ArchitectureFileView.tsx`](../../features/mobile/files/ArchitectureFileView.tsx.md)
- [`src/frontend/features/mobile/files/FileBrowser.tsx`](../../features/mobile/files/FileBrowser.tsx.md)
- [`src/frontend/features/navigation/useWorkspaceDocuments.ts`](../../features/navigation/useWorkspaceDocuments.ts.md)
- [`src/frontend/features/navigation/workspaceTree.ts`](../../features/navigation/workspaceTree.ts.md)
- [`src/frontend/lib/client/api/references.ts`](../client/api/references.ts.md)
- [`src/frontend/lib/client/state/resources.ts`](../client/state/resources.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`isArchitecturePath`](#interface-isArchitecturePath) | constant | ×8 | ×11 | Any `.c4` source in a project's workspace, nested folders included: `graph/&lt;slug>/backend/api.c4`. | `src/frontend/lib/domain/architecturePaths.ts:6` |
| [`architectureSlug`](#interface-architectureSlug) | constant | ×7 | ×7 | `graph/&lt;slug>/backend/api.c4` -> `&lt;slug>`. | `src/frontend/lib/domain/architecturePaths.ts:8` |
| [`architectureSource`](#interface-architectureSource) | constant | ×6 | ×6 | `graph/&lt;slug>/backend/api.c4` -> `backend/api.c4`, the path inside the workspace. | `src/frontend/lib/domain/architecturePaths.ts:10` |
| [`defaultArchitectureEntry`](#interface-defaultArchitectureEntry) | constant | ×2 | ×3 | The entry a window opens without a file: the first system, else the first entry that has a view. | `src/frontend/lib/domain/architecturePaths.ts:12-13` |

<a id="interface-isArchitecturePath"></a>

**`isArchitecturePath`** · `src/frontend/lib/domain/architecturePaths.ts:6` · constant · ×8 files · ×11 uses

```ts
export const isArchitecturePath
```

Any `.c4` source in a project's workspace, nested folders included: `graph/<slug>/backend/api.c4`.

<a id="interface-architectureSlug"></a>

**`architectureSlug`** · `src/frontend/lib/domain/architecturePaths.ts:8` · constant · ×7 files · ×7 uses

```ts
export const architectureSlug
```

`graph/<slug>/backend/api.c4` -> `<slug>`.

<a id="interface-architectureSource"></a>

**`architectureSource`** · `src/frontend/lib/domain/architecturePaths.ts:10` · constant · ×6 files · ×6 uses

```ts
export const architectureSource
```

`graph/<slug>/backend/api.c4` -> `backend/api.c4`, the path inside the workspace.

<a id="interface-defaultArchitectureEntry"></a>

**`defaultArchitectureEntry`** · `src/frontend/lib/domain/architecturePaths.ts:12-13` · constant · ×2 files · ×3 uses

```ts
export const defaultArchitectureEntry
```

The entry a window opens without a file: the first system, else the first entry that has a view.
