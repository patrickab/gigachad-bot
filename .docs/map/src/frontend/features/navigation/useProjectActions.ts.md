# `src/frontend/features/navigation/useProjectActions.ts`

Renames, archives and deletes projects from their sidebar rows.

A rename moves the project's files and can change its slug, the identifier that prefixes its chats and files. Open documents of the project are therefore saved first, and afterwards the owner is told, so open tabs can follow, and the chat list is read again.

Consumes:
- The project context's rename, archive and delete, the branch context's refresh and the undo-delete scheduler
- The owner's save of a project's open documents and its follow-up of a changed slug

Provides:
- A rename that rejects with the reason, e.g. a taken name or an open document that could not be saved, in which case the project is not renamed
- Delete with undo, and archive or restore with an error text for the sidebar

Invariants:
- The pending delete key is `project:<slug>`: the sidebar hides the row by that exact key
- Open documents are saved before the rename: it moves the files, and their editors reopen from what is stored

Facts:
- An archive change requested while another one runs is ignored
- A failed chat refresh after a rename is swallowed, the rename itself still counts as done

## Directory

- [`src/frontend/features/navigation/`](../navigation.md)

## Imports

- [`src/frontend/contexts/ProjectContext.tsx`](../../contexts/ProjectContext.tsx.md)
- [`src/frontend/contexts/UndoDeleteContext.tsx`](../../contexts/UndoDeleteContext.tsx.md)
- [`src/frontend/features/navigation/BranchContext.tsx`](BranchContext.tsx.md)
- [`src/frontend/hooks/useAsyncAction.ts`](../../hooks/useAsyncAction.ts.md)
- [`src/frontend/lib/domain/projects.ts`](../../lib/domain/projects.ts.md)

## Imported by

- [`src/frontend/features/navigation/SidebarBody.tsx`](SidebarBody.tsx.md)
- [`src/frontend/features/navigation/workspaceTree.ts`](workspaceTree.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useProjectActions`](#interface-useProjectActions) | function | ×2 | ×2 |  | `src/frontend/features/navigation/useProjectActions.ts:16-41` |
| [`ProjectRenameHandlers`](#interface-ProjectRenameHandlers) | interface | ×1 | ×1 |  | `src/frontend/features/navigation/useProjectActions.ts:10-14` |

<a id="interface-useProjectActions"></a>

**`useProjectActions`** · `src/frontend/features/navigation/useProjectActions.ts:16-41` · function · ×2 files · ×2 uses

```ts
export function useProjectActions({ saveProjectDocuments, onProjectRenamed }: ProjectRenameHandlers)
```

<a id="interface-ProjectRenameHandlers"></a>

**`ProjectRenameHandlers`** · `src/frontend/features/navigation/useProjectActions.ts:10-14` · interface · ×1 files · ×1 uses

```ts
export interface ProjectRenameHandlers
```
