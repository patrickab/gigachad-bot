# `src/frontend/features/editor/diff/useDiffNeovim.ts`

Opens a changed file in Neovim against its committed version, saves it and follows changes on disk

Lets a person fix something directly from the folder diff. While the file is open, changes others make to it on disk are passed into the editor's buffer.

Consumes:
- The backend's content of a changed file together with its HEAD version
- File change events for the edited path

Provides:
- The editing session with its opening and error state, and a callback to the diff when the editor closes
- A change on disk also becomes the open document's content, so a restart of a stopped session opens the current text
- A save is written over the base Neovim names; the stored text, which may hold a merged change, becomes the document's content and goes back to the buffer, and a refused one changes neither

Invariants:
- The text last read or written must be recorded on every save, otherwise the change event of the editor's own save is pushed back into the buffer

State:
- The open document until the editor closes, and the text last known to be on disk

Facts:
- The edited path is `<root>/<file>`; the diff viewer derives the active file from it
- Failures to read the file after a change on disk are ignored silently

## Directory

- [`src/frontend/features/editor/diff/`](../diff.md)

## Imports

- [`src/frontend/features/editor/NeovimEditor.tsx`](../NeovimEditor.tsx.md)
- [`src/frontend/features/editor/openDocuments.ts`](../openDocuments.ts.md)
- [`src/frontend/hooks/useFollowFiles.ts`](../../../hooks/useFollowFiles.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/paths.ts`](../../../lib/paths.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/diff/DiffViewer.tsx`](DiffViewer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useDiffNeovim`](#interface-useDiffNeovim) | function | ×1 | ×1 | `saveOpenDocument(saveId)` saves the edited file. `onReturn` runs when the editor closes. | `src/frontend/features/editor/diff/useDiffNeovim.ts:11-68` |

<a id="interface-useDiffNeovim"></a>

**`useDiffNeovim`** · `src/frontend/features/editor/diff/useDiffNeovim.ts:11-68` · function · ×1 files · ×1 uses

```ts
export function useDiffNeovim(root: string, saveId: string, onReturn: () => void)
```

`saveOpenDocument(saveId)` saves the edited file. `onReturn` runs when the editor closes.
