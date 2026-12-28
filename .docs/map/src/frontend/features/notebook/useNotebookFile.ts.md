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
- A refused save is retried once
- A failed read is a load error until the notebook is open; afterwards the notebook stays shown and the failure is reported as a save error

Invariants:
- A newly bound model first catches up with disk changes made since the load
- A rename moves reads and writes to the new path without reading the file again, unless it was never read
- A released model gets no merge, so its save writes only while the file's normalized content is what that model last merged; else it fails and the file keeps the other change
- An open notebook must stay shown when a later read fails, else its unsaved changes are lost

State:
- The bound model, its detach function and the running saves in refs, the last disk state in the file document hook

Facts:
- Disk text that does not parse counts as a failed read, also when it is only half written: saves write nothing until a read succeeds, and a save tries that read first
- Unbinding the model and unmounting flush the pending save
- A disposed model is not saved
- A blank file opens as an empty notebook, other unparsable content is an error and is left untouched
- Disk changes are merged only into the bound model, while the document hook's saved state moves on for every model, so each running save of a released model remembers what that model last merged
- The edits live in the notebook's shared model, so the file document hook never sees an unsaved edit here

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
| [`useNotebookFile`](#interface-useNotebookFile) | function | ×1 | ×1 | Load, save and follow the notebook file at `path`. A new `path` is a rename and does not reload. | `src/frontend/features/notebook/useNotebookFile.ts:70-159` |
| [`NOTEBOOK_SAVE_DELAY_MS`](#interface-NOTEBOOK_SAVE_DELAY_MS) | constant | ×0 | ×0 | Quiet time after the last change before it is saved. | `src/frontend/features/notebook/useNotebookFile.ts:21` |
| [`NOTEBOOK_SAVE_MAX_WAIT_MS`](#interface-NOTEBOOK_SAVE_MAX_WAIT_MS) | constant | ×0 | ×0 | Longest a change waits for that quiet, so a cell streaming output keeps saving. | `src/frontend/features/notebook/useNotebookFile.ts:23` |

<a id="interface-useNotebookFile"></a>

**`useNotebookFile`** · `src/frontend/features/notebook/useNotebookFile.ts:70-159` · function · ×1 files · ×1 uses

```ts
export function useNotebookFile(path: string)
```

Load, save and follow the notebook file at `path`. A new `path` is a rename and does not reload.

- `initial`: the notebook to create the editor from, null while loading. Later changes only reach the bound model
- `bindModel`: hands over the editor's model, whose changes are then saved by themselves, or null when it goes away
- `save`: writes at once, resolves false when that failed

<a id="interface-NOTEBOOK_SAVE_DELAY_MS"></a>

**`NOTEBOOK_SAVE_DELAY_MS`** · `src/frontend/features/notebook/useNotebookFile.ts:21` · constant · ×0 files · ×0 uses

```ts
export const NOTEBOOK_SAVE_DELAY_MS
```

Quiet time after the last change before it is saved.

<a id="interface-NOTEBOOK_SAVE_MAX_WAIT_MS"></a>

**`NOTEBOOK_SAVE_MAX_WAIT_MS`** · `src/frontend/features/notebook/useNotebookFile.ts:23` · constant · ×0 files · ×0 uses

```ts
export const NOTEBOOK_SAVE_MAX_WAIT_MS
```

Longest a change waits for that quiet, so a cell streaming output keeps saving.
