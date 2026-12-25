# `src/frontend/features/navigation/useWorkspaceDocuments.ts`

Lists each project's files and the loose notes for the sidebar, and creates, moves, uploads and deletes them.

Files are stored in the project or lie on disk, either in its workbench folder, where LaTeX and Markdown are edited, or in a mounted folder they were added from. This hook hides that difference from the sidebar's rows and opens new files in the right editor.

Consumes:
- Shared document, notes and LaTeX template set resources, kept current elsewhere
- The platform's file chooser: the browser's or the desktop app's
- The branch context's chat move, for dragged chats
- The new path the backend answers to a move

Provides:
- File creation: LaTeX on disk (a plain file, or a folder with `main.tex` from a template set), Markdown and unknown kinds stored in the project
- Uploads that store every picked file the backend accepts and name each refused one with its reason
- Moves of canvases, stored files and chats into another project, and of stored files into a folder on disk
- Opening a project's architecture, which creates its first source file when it has none
- Delete with undo, including attached documents such as a PDF's extracted text

Invariants:
- Every action that succeeds refreshes the project lists it changed; an upload reads the list again only after all its files have settled, refused ones included
- A document's move is announced before the lists are read again: until then an open editor still saves to the old path and would recreate the file there
- Architecture sources never move
- The pending delete key is `document:<scope>:<path>`: the sidebar hides the row by that exact key

State:
- The last error of an upload or LaTeX promotion

Facts:
- Creating or uploading a file under a taken name is refused and leaves the existing document alone, also while its deletion waits for undo and its row is hidden
- Every path the backend reports as removed is announced, so tabs showing it close; a canvas only unlinked from the project stays shown
- Any dragged path that is no canvas, stored file or architecture source is treated as a chat
- Without the workbench there is no file type choice and new files are Markdown unless the typed name has its own extension

## Directory

- [`src/frontend/features/navigation/`](../navigation.md)

## Imports

- [`src/frontend/components/ui/file-tree/FileTree.tsx`](../../components/ui/file-tree/FileTree.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/contexts/UndoDeleteContext.tsx`](../../contexts/UndoDeleteContext.tsx.md)
- [`src/frontend/hooks/useResource.ts`](../../hooks/useResource.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/architecturePaths.ts`](../../lib/domain/architecturePaths.ts.md)
- [`src/frontend/lib/domain/projects.ts`](../../lib/domain/projects.ts.md)
- [`src/frontend/lib/platform/index.ts`](../../lib/platform/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/navigation/SidebarBody.tsx`](SidebarBody.tsx.md)
- [`src/frontend/features/navigation/workspaceTree.ts`](workspaceTree.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useWorkspaceDocuments`](#interface-useWorkspaceDocuments) | function | ×2 | ×2 | Loose notes and project documents of the sidebar, with the actions that change them. Every tab shares the lists,… | `src/frontend/features/navigation/useWorkspaceDocuments.ts:49-169` |
| [`isStoredProjectFile`](#interface-isStoredProjectFile) | constant | ×1 | ×2 | Whether `path` is a file stored in a project (not a canvas or a file on disk), the kind that can move into a folder. | `src/frontend/features/navigation/useWorkspaceDocuments.ts:26` |

<a id="interface-useWorkspaceDocuments"></a>

**`useWorkspaceDocuments`** · `src/frontend/features/navigation/useWorkspaceDocuments.ts:49-169` · function · ×2 files · ×2 uses

```ts
export function useWorkspaceDocuments({
  projects, moveHistory, workbench = false, onItemOpen,
}: WorkspaceDocumentsOptions)
```

Loose notes and project documents of the sidebar, with the actions that change them. Every tab shares the lists, `watchDocumentLists` keeps them current.

<a id="interface-isStoredProjectFile"></a>

**`isStoredProjectFile`** · `src/frontend/features/navigation/useWorkspaceDocuments.ts:26` · constant · ×1 files · ×2 uses

```ts
export const isStoredProjectFile
```

Whether `path` is a file stored in a project (not a canvas or a file on disk), the kind that can move into a folder.
