# `src/frontend/features/notebook/useNotebookFile.ts`

Loads a notebook file, saves the editor's changes to it and merges in changes others write to disk.

The notebook editor owns the content once it runs, this hook keeps it and the file in step. It adds the notebook-specific part (when to save, how a disk change merges) to the app's general file document hook, which handles loading, following, echo suppression and the order of reads and writes.

Consumes:
- The general file document hook for load, follow, echo guard, ordering and the base of each write
- Parsing, serializing and merging from `notebookSync.ts`
- The Yjs `update` event of the bound model as the signal that something changed
- A write that the backend refuses with 409 when the file no longer holds the text the save was made from

Provides:
- The content for the editor's first render, which never changes afterwards
- Autosave after 800 ms of quiet, at the latest after 5 s, so a cell that streams output still gets saved
- An immediate save that resolves false on failure
- No write when the file already holds what the model does
- A refused save is retried once after the refusing change was merged into the bound model

Invariants:
- A newly bound model first catches up with disk changes made since the load
- A rename moves reads and writes to the new path without reading the file again
- A refused save is retried only while its model is still bound, as only the bound model gets the merge

State:
- The bound model and its detach function in refs, the last disk state in the file document hook

Facts:
- Disk text that does not parse is ignored as half written, the write that completes it reports again
- Unbinding the model and unmounting flush the pending save; if that save is refused the edit is dropped and the file keeps the other change
- A blank file opens as an empty notebook, other unparsable content is an error and is left untouched

## Directory

- [`src/frontend/features/notebook/`](../notebook.md)

## Imports

- [`src/frontend/features/notebook/notebookSync.ts`](notebookSync.ts.md)
- [`src/frontend/hooks/useAsyncAction.ts`](../../hooks/useAsyncAction.ts.md)
- [`src/frontend/hooks/useDebouncedSave.ts`](../../hooks/useDebouncedSave.ts.md)
- [`src/frontend/hooks/useRootFileDocument.ts`](../../hooks/useRootFileDocument.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/notebook/NotebookEditor.tsx`](NotebookEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useNotebookFile`](#interface-useNotebookFile) | function | ×1 | ×1 | Load, save and follow one notebook file. The notebook editor owns the content once it runs: `initial` is for its first… | `src/frontend/features/notebook/useNotebookFile.ts:73-158` |
| [`NOTEBOOK_SAVE_DELAY_MS`](#interface-NOTEBOOK_SAVE_DELAY_MS) | constant | ×0 | ×0 | Quiet time after the last model change before it is saved. | `src/frontend/features/notebook/useNotebookFile.ts:22` |
| [`NOTEBOOK_SAVE_MAX_WAIT_MS`](#interface-NOTEBOOK_SAVE_MAX_WAIT_MS) | constant | ×0 | ×0 | Longest a changed model waits for that quiet, so a cell streaming output keeps saving. | `src/frontend/features/notebook/useNotebookFile.ts:24` |

<a id="interface-useNotebookFile"></a>

**`useNotebookFile`** · `src/frontend/features/notebook/useNotebookFile.ts:73-158` · function · ×1 files · ×1 uses

```ts
export function useNotebookFile(path: string)
```

Load, save and follow one notebook file. The notebook editor owns the content once it runs: `initial` is for its first render only.

- `initial` is the file's notebook with text as strings, null while loading. A blank file loads as an empty notebook, any other file that does not parse sets `error`
- `bindModel` gives the hook the editor's shared model (`null` when it goes away, which saves what is pending). Changes to it save after `NOTEBOOK_SAVE_DELAY_MS` of quiet,
  in the file's own style, and a save that would not change the file does not write
- `save` writes at once (Ctrl+S, Neovim) and resolves false when that failed. A failed save of either kind sets `saveError` until the next one succeeds
- Changes written on disk by anyone else are merged into the bound model (`applyIncomingNotebook`), this hook's own writes are ignored when they echo back
- A save the store refuses, because the file changed first, merges that change into the bound model and saves the result
- A new `path` (rename) moves the reads and writes to it without a reload. `reload` retries a failed load

Load, echo guard, follow and the ordering of saves and reads are `useRootFileDocument`'s, the debounce is `useDebouncedCall`'s. What is left here is the model: when to save it and how a disk change merges into it.

<a id="interface-NOTEBOOK_SAVE_DELAY_MS"></a>

**`NOTEBOOK_SAVE_DELAY_MS`** · `src/frontend/features/notebook/useNotebookFile.ts:22` · constant · ×0 files · ×0 uses

```ts
export const NOTEBOOK_SAVE_DELAY_MS
```

Quiet time after the last model change before it is saved.

<a id="interface-NOTEBOOK_SAVE_MAX_WAIT_MS"></a>

**`NOTEBOOK_SAVE_MAX_WAIT_MS`** · `src/frontend/features/notebook/useNotebookFile.ts:24` · constant · ×0 files · ×0 uses

```ts
export const NOTEBOOK_SAVE_MAX_WAIT_MS
```

Longest a changed model waits for that quiet, so a cell streaming output keeps saving.
