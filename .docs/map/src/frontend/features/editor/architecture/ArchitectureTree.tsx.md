# `src/frontend/features/editor/architecture/ArchitectureTree.tsx`

The architecture window's file tree: lists systems, modules and saved views, creates and deletes them.

It shows a project's LikeC4 files by what they declare: a system as a folder of its modules, then saved views, then other hand-written files. Selecting a row points the window at that file.

Consumes:
- The workspace's tree entries and their roles as the server classified them
- The app's undo-delete context, which delays each delete until its undo window closes
- The row markup of the shared file tree (its `group/row` class, labelled icon buttons), which the touch sizes select

Provides:
- Creation of systems, modules and views, opening the file the server created
- Deletion of a system together with its modules

Invariants:
- Undo keys are named after the first path of a delete, so a pending system delete hides its modules through the system's key
- The current file is read through a ref when a delete commits, since the user may have moved on by then

State:
- Expanded folders, remembered on the device under the architecture tree setting

Facts:
- Closed, it stays mounted and inert
- A deleted row disappears at once, while its file and diagram remain until the delete commits
- A module whose system has no file of its own is listed under "Other files"
- A refused name throws, which keeps the name field open with the server's reason

## Directory

- [`src/frontend/features/editor/architecture/`](../architecture.md)

## Imports

- [`src/frontend/components/ui/SidePanel.tsx`](../../../components/ui/SidePanel.tsx.md)
- [`src/frontend/components/ui/file-tree/FileTree.tsx`](../../../components/ui/file-tree/FileTree.tsx.md)
- [`src/frontend/components/ui/file-tree/useFileTree.ts`](../../../components/ui/file-tree/useFileTree.ts.md)
- [`src/frontend/contexts/UndoDeleteContext.tsx`](../../../contexts/UndoDeleteContext.tsx.md)
- [`src/frontend/features/editor/architecture/useArchitectureView.ts`](useArchitectureView.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/architecture.ts`](../../../lib/domain/architecture.ts.md)
- [`src/frontend/lib/settings/deviceSettings.ts`](../../../lib/settings/deviceSettings.ts.md)

## Imported by

- [`src/frontend/features/editor/architecture/ArchitectureWindow.tsx`](ArchitectureWindow.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ArchitectureTree`](#interface-ArchitectureTree) | function | ×1 | ×1 | The project's architecture as files: systems (a folder whose own file declares one system) with their modules, saved… | `src/frontend/features/editor/architecture/ArchitectureTree.tsx:24-96` |

<a id="interface-ArchitectureTree"></a>

**`ArchitectureTree`** · `src/frontend/features/editor/architecture/ArchitectureTree.tsx:24-96` · function · ×1 files · ×1 uses

```tsx
export function ArchitectureTree({ slug, workspace, current, onOpen, mutate, open, overlay }: {
  slug: string
  workspace: ArchitectureWorkspace
  current: string
  onOpen: (file: string) => void
  mutate: Mutate
  open: boolean
  /** Lies over the diagram instead of beside it, for a window too narrow to give up the width. */
  overlay: boolean
})
```

The project's architecture as files: systems (a folder whose own file declares
one system) with their modules, saved views, and anything else hand-written.
Creating writes LikeC4 from templates; deleting a system takes its modules
along, and the server drops the connections and view entries naming them.
A deleted row leaves the tree at once, but its files (and so the diagram) stay
until the delete commits when the undo window closes.
