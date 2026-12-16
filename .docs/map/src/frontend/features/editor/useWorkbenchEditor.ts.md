# `src/frontend/features/editor/useWorkbenchEditor.ts`

?

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imports

- [`src/frontend/features/editor/NeovimEditor.tsx`](NeovimEditor.tsx.md)
- [`src/frontend/features/editor/neovimProtocol.ts`](neovimProtocol.ts.md)
- [`src/frontend/hooks/useFollowFiles.ts`](../../hooks/useFollowFiles.ts.md)
- [`src/frontend/hooks/useRootFileDocument.ts`](../../hooks/useRootFileDocument.ts.md)
- [`src/frontend/lib/backend/api/index.ts`](../../lib/backend/api/index.ts.md)
- [`src/frontend/lib/backend/fileEvents.ts`](../../lib/backend/fileEvents.ts.md)
- [`src/frontend/lib/backend/syncStream.ts`](../../lib/backend/syncStream.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/RootFileView.tsx`](RootFileView.tsx.md)
- [`src/frontend/features/workbench/Workbench.tsx`](../workbench/Workbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useWorkbenchEditor`](#interface-useWorkbenchEditor) | function | ×2 | ×2 | One Neovim session over the files of a workbench: the shown file and every other file shown since, as hidden buffers. | `src/frontend/features/editor/useWorkbenchEditor.ts:67-252` |

<a id="interface-useWorkbenchEditor"></a>

**`useWorkbenchEditor`** · `src/frontend/features/editor/useWorkbenchEditor.ts:67-252` · function · ×2 files · ×2 uses

```ts
export function useWorkbenchEditor({ path, enabled, onPathChange, onSaved, onClose, onSelection, onForwardSearch, onNotice }: WorkbenchEditorOptions): WorkbenchEditor
```

One Neovim session over the files of a workbench: the shown file and every other file shown since, as hidden buffers.

- The session starts with the first `path` and learns later ones through `open_file`, loading each from disk once
- `reveal` of a file that is not shown keeps its line and column until the owner's `path` reaches that file and Neovim took it
- A `:bnext` in Neovim reports the new buffer to `onPathChange`, the owner's `path` follows
- Saves go to the path Neovim names, one write at a time
- A file this device renames (`onFileMove`) or any device does (a change event with `moved_to`) is renamed in Neovim, unsaved edits stay
- A restart keeps the first file and the shown one, the other buffers are gone
- Every change of an open file from outside Neovim (the agent, a terminal, another device) is read and pushed into Neovim when it differs from its synced text, the backend merges it into unsaved edits
- A file closed or renamed while it was read is not pushed
- A failed read or a push Neovim could not take yet is left to the file's next change
