# `src/frontend/features/editor/useWorkbenchEditor.ts`

Edits several files in one Neovim session, keeping its buffers in step with the disk, renames and the shown file.

Used by surfaces that switch between files, such as the side panel. The first file starts the session and each later one becomes another buffer, so unsaved edits survive switching. It reconciles three sides: the path its owner shows, the buffer Neovim shows and the text on disk.

Consumes:
- The Neovim session hook, its commands and its running/stopped status
- The app's file change feed and rename events
- The backend's file read and write routes

Provides:
- Changes from outside Neovim are pushed into its buffer and merged there into unsaved edits, on the file's change event or when the owner asks for a fresh read
- The text it holds per file follows the disk also while no session takes the change (stopped or Neovim off), for a rendered view and a restart
- Jumping to a line in any file: the jump waits for the file's buffer and for a session still opening; in the shown file a stopped session refuses it with a notice
- Refused commands of the owner and files that did not open reach the owner as a notice; a refused push of a disk change does not

Invariants:
- The session is named after its first file for good; only the buffer's path follows renames
- The path Neovim shows is kept in a ref, because it must be right before the owner's path catches up
- Writes run one after another, in the order they were saved
- A failed open never removes a file from the synced texts: dropping the first file ends the session and its unsaved edits

State:
- Per open file its text on disk as last read or saved, held both as state and as a ref for callbacks between renders

Facts:
- Neovim's saves are written over the base the session names; the stored text the write answers becomes the synced text, reaches the owner's `onSaved` and goes back to the buffer, a refused write changes none of these
- The push of a disk change ignores the session's answer: withholding the text on a refusal would let a rendered view edit and write back the old text
- The synced text is not the buffer's text: unsaved edits are only in Neovim
- A file that cannot open puts the owner back on the file shown before; the file stays registered, as `open_failed` also reports a failed jump to a line in an open file
- `open_file` is sent once: the Neovim session holds it while it opens, and a stopped session takes nothing, so its restart shows the file
- While the session is stopped a newly shown file is neither read nor opened, so its load error shows only after a restart
- A restart opens the first and the shown file again and drops the other buffers; the unsaved edits of all of them are lost
- A failed read of a changed file is ignored: the write that completes it reports again

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imports

- [`src/frontend/features/editor/NeovimEditor.tsx`](NeovimEditor.tsx.md)
- [`src/frontend/features/editor/neovimProtocol.ts`](neovimProtocol.ts.md)
- [`src/frontend/hooks/useFollowFiles.ts`](../../hooks/useFollowFiles.ts.md)
- [`src/frontend/hooks/useRootFileDocument.ts`](../../hooks/useRootFileDocument.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/RootFileView.tsx`](RootFileView.tsx.md)
- [`src/frontend/features/workbench/Workbench.tsx`](../workbench/Workbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useWorkbenchEditor`](#interface-useWorkbenchEditor) | function | ×2 | ×2 | One Neovim session over the files of a workbench: the shown file and every other file shown since, as hidden buffers. | `src/frontend/features/editor/useWorkbenchEditor.ts:81-275` |
| [`WorkbenchEditor`](#interface-WorkbenchEditor) | interface | ×1 | ×2 |  | `src/frontend/features/editor/useWorkbenchEditor.ts:35-63` |

<a id="interface-useWorkbenchEditor"></a>

**`useWorkbenchEditor`** · `src/frontend/features/editor/useWorkbenchEditor.ts:81-275` · function · ×2 files · ×2 uses

```ts
export function useWorkbenchEditor({ path, enabled, onPathChange, onSaved, onClose, onSelection, onForwardSearch, onNotice }: WorkbenchEditorOptions): WorkbenchEditor
```

One Neovim session over the files of a workbench: the shown file and every other file shown since, as hidden buffers.

- The session starts with the first `path` and learns later ones through `open_file`, loading each from disk once
- While the session is stopped no newly shown file is read or opened, a restart does it
- `reveal` of a file that is not shown keeps its line and column until the owner's `path` reaches that file and Neovim took it
- A `:bnext` in Neovim reports the new buffer to `onPathChange`, the owner's `path` follows
- Saves go to the path Neovim names, over the base it names, one write at a time. The stored text, which may hold a merged change, becomes the synced one
- A file this device renames (`onFileMove`) or any device does (a change event with `moved_to`) is renamed in Neovim, unsaved edits stay
- A restart keeps the first file and the shown one, the other buffers are gone
- `:q` starts a fresh session behind `onClose`: a workbench whose window closed stays mounted and shows again when its file is opened
- Every change of an open file from outside Neovim (the agent, a terminal, another device) is read and, when it differs from its synced text, becomes that text and is pushed into Neovim, the backend merges it into unsaved edits
- Without a running session the change still becomes the synced text, which the rendered pane shows and a restart opens
- A file closed or renamed while it was read is not pushed
- A failed read is left to the file's next change

<a id="interface-WorkbenchEditor"></a>

**`WorkbenchEditor`** · `src/frontend/features/editor/useWorkbenchEditor.ts:35-63` · interface · ×1 files · ×2 uses

```ts
export interface WorkbenchEditor
```
