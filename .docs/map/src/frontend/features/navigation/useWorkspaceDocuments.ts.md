# `src/frontend/features/navigation/useWorkspaceDocuments.ts`

The sidebar's loose notes and project documents, with the actions that create, move, upload and delete them.

## Directory

- [`src/frontend/features/navigation/`](../navigation.md)

## Imports

- [`src/frontend/components/ui/file-tree/FileTree.tsx`](../../components/ui/file-tree/FileTree.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/contexts/UndoDeleteContext.tsx`](../../contexts/UndoDeleteContext.tsx.md)
- [`src/frontend/hooks/useResource.ts`](../../hooks/useResource.ts.md)
- [`src/frontend/lib/backend/api/index.ts`](../../lib/backend/api/index.ts.md)
- [`src/frontend/lib/backend/fileEvents.ts`](../../lib/backend/fileEvents.ts.md)
- [`src/frontend/lib/backend/resources.ts`](../../lib/backend/resources.ts.md)
- [`src/frontend/lib/domain/architecturePaths.ts`](../../lib/domain/architecturePaths.ts.md)
- [`src/frontend/lib/domain/projects.ts`](../../lib/domain/projects.ts.md)
- [`src/frontend/lib/platform/index.ts`](../../lib/platform/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/navigation/Sidebar.tsx`](Sidebar.tsx.md)
- [`src/frontend/features/navigation/workspaceTree.ts`](workspaceTree.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useWorkspaceDocuments`](#interface-useWorkspaceDocuments) | function | ×2 | ×2 | Loose notes and project documents of the sidebar, with the actions that change them. Every tab shares the lists,… | `src/frontend/features/navigation/useWorkspaceDocuments.ts:47-168` |
| [`isStoredProjectFile`](#interface-isStoredProjectFile) | constant | ×1 | ×2 | Whether `path` is a file stored in a project (not a canvas or a file on disk), the kind that can move into a folder. | `src/frontend/features/navigation/useWorkspaceDocuments.ts:23` |

<a id="interface-useWorkspaceDocuments"></a>

**`useWorkspaceDocuments`** · `src/frontend/features/navigation/useWorkspaceDocuments.ts:47-168` · function · ×2 files · ×2 uses

```ts
export function useWorkspaceDocuments({
  projects, moveHistory, workbench = false, onItemOpen, onCanvasDeleted,
}: WorkspaceDocumentsOptions)
```

Loose notes and project documents of the sidebar, with the actions that change them. Every tab shares the lists, `watchDocumentLists` keeps them current.

<a id="interface-isStoredProjectFile"></a>

**`isStoredProjectFile`** · `src/frontend/features/navigation/useWorkspaceDocuments.ts:23` · constant · ×1 files · ×2 uses

```ts
export const isStoredProjectFile
```

Whether `path` is a file stored in a project (not a canvas or a file on disk), the kind that can move into a folder.
