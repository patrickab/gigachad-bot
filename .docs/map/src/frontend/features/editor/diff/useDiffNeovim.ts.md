# `src/frontend/features/editor/diff/useDiffNeovim.ts`

Opens a changed file in Neovim against its committed version, saves it and follows renames and changes on disk.

Lets a person fix something directly from the folder diff. One hook tracks which file is edited, a second runs its Neovim session; while the file is open, changes others make to it on disk are passed into the editor's buffer.

Consumes:
- The backend's content of a changed file together with its HEAD version
- The shared loading, saving and following of one file from disk
- The app's file rename events
- The Neovim session hook and the registry of open document editors

Provides:
- Which file is edited, with its opening and error state
- The editing session of that file, with a callback when the editor closes
- A change on disk also becomes the open document's content, so a restart of a stopped session opens the current text
- A save is written over the base Neovim names; the stored text, which may hold a merged change, goes back to the buffer
- A save refused as a conflict fails, and the stored text becomes the new base and is pushed into the buffer

Invariants:
- The session is named after the path at its opening: a new name would end the session, which a rename must not
- A caller mounts the session once per edited file

State:
- The edited file with its path, which follows renames, its text at opening and its HEAD text, until the editor is left

Facts:
- A failed read of the file after a change on disk is not shown in the diff

## Directory

- [`src/frontend/features/editor/diff/`](../diff.md)

## Imports

- [`src/frontend/features/editor/NeovimEditor.tsx`](../NeovimEditor.tsx.md)
- [`src/frontend/features/editor/openDocuments.ts`](../openDocuments.ts.md)
- [`src/frontend/hooks/useRootFileDocument.ts`](../../../hooks/useRootFileDocument.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/paths.ts`](../../../lib/paths.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/diff/DiffViewer.tsx`](DiffViewer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DiffNeovimOptions`](#interface-DiffNeovimOptions) | interface | ×1 | ×1 |  | `src/frontend/features/editor/diff/useDiffNeovim.ts:51-59` |
| [`useDiffNeovim`](#interface-useDiffNeovim) | function | ×1 | ×1 | The Neovim session of `file`, which ends when this unmounts: mount it once per edit, a rename keeps it. | `src/frontend/features/editor/diff/useDiffNeovim.ts:62-91` |
| [`useEditedDiffFile`](#interface-useEditedDiffFile) | function | ×1 | ×1 | Which file of the checkout `root` is edited. `editFile` takes a path in `root`. | `src/frontend/features/editor/diff/useDiffNeovim.ts:19-49` |
| [`EditedDiffFile`](#interface-EditedDiffFile) | interface | ×0 | ×0 |  | `src/frontend/features/editor/diff/useDiffNeovim.ts:10-16` |

<a id="interface-DiffNeovimOptions"></a>

**`DiffNeovimOptions`** · `src/frontend/features/editor/diff/useDiffNeovim.ts:51-59` · interface · ×1 files · ×1 uses

```ts
export interface DiffNeovimOptions
```

<a id="interface-useDiffNeovim"></a>

**`useDiffNeovim`** · `src/frontend/features/editor/diff/useDiffNeovim.ts:62-91` · function · ×1 files · ×1 uses

```ts
export function useDiffNeovim({ file: { path, openedText, headText }, saveId, onSaveError, onQuit }: DiffNeovimOptions)
```

The Neovim session of `file`, which ends when this unmounts: mount it once per edit, a rename keeps it.

<a id="interface-useEditedDiffFile"></a>

**`useEditedDiffFile`** · `src/frontend/features/editor/diff/useDiffNeovim.ts:19-49` · function · ×1 files · ×1 uses

```ts
export function useEditedDiffFile(root: string)
```

Which file of the checkout `root` is edited. `editFile` takes a path in `root`.

<a id="interface-EditedDiffFile"></a>

**`EditedDiffFile`** · `src/frontend/features/editor/diff/useDiffNeovim.ts:10-16` · interface · ×0 files · ×0 uses

```ts
export interface EditedDiffFile
```
