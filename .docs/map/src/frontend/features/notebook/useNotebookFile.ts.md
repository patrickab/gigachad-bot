# `src/frontend/features/notebook/useNotebookFile.ts`

Loads a notebook file, saves the editor's changes to it and merges in changes others write to disk.

The notebook editor owns the content once it runs, this hook keeps it and the file in step. It adds the notebook-specific part (when to save, how a disk change merges, what to tell the user about text lost after the editor closed) to the app's general file document hook, which handles loading, following, echo suppression and the order of reads and writes.

Consumes:
- The general file document hook for load, follow, echo guard, ordering and the base of each write
- Parsing, serializing, merging and finding lost cell lines from `notebookSync.ts`
- The Yjs `update` event of the bound model as the signal that something changed
- A write that the backend refuses with 409 when the file no longer holds the text the save was made from, with code `file_gone` when the file was deleted or moved
- The app-wide lost-text messages of `components/ui/ReplacedTexts.tsx`, which outlive the editor

Provides:
- The content for the editor's first render, which never changes afterwards
- Autosave after 800 ms of quiet, at the latest after 5 s, so a cell that streams output still gets saved
- An immediate save that resolves false on failure
- Whether the last failed save was refused because the file is gone
- No write when the file already holds what the model does
- A save refused because the file holds other text is retried once; one refused as gone is not
- A failed read is a load error until the notebook is open; afterwards the notebook stays shown and the failure is reported as a save error
- After unmount, a failed save raises an `unsaved` message with the typed lines the file lacks, unless another save of the same model is still running or waiting on the debounce
- After unmount, a merge of a disk change into the bound model that drops typed lines raises a `replaced` message with them

Invariants:
- A newly bound model first catches up with disk changes made since the load
- A rename moves reads and writes to the new path without reading the file again, unless it was never read
- A released model gets no merge, so its save writes only while the file's normalized content is what that model last merged; else it fails and the file keeps the other change
- An open notebook must stay shown when a later read fails, else its unsaved changes are lost

State:
- The bound model, its detach function, the running saves, whether the editor is closed, whether the last finished save failed and whether the last failure was a gone file in refs; the last disk state in the file document hook

Facts:
- Only a write refused with `file_gone` counts as gone: a save stopped because an earlier read already failed throws a plain error and does not
- Disk text that does not parse counts as a failed read, also when it is only half written: saves write nothing until a read succeeds, and a save tries that read first
- Unbinding the model flushes the pending save; unmounting does too, but saves the bound model at once if the last save failed
- The `unsaved` message also appears, without text, when no typed line is lost
- A disposed model is not saved
- A blank file opens as an empty notebook, other unparsable content is an error and is left untouched
- Disk changes are merged only into the bound model, while the document hook's saved state moves on for every model, so each running save of a released model remembers what that model last merged
- The edits live in the notebook's shared model, so the file document hook never sees an unsaved edit here

## Directory

- [`src/frontend/features/notebook/`](../notebook.md)

## Imports

- [`src/frontend/components/ui/ReplacedTexts.tsx`](../../components/ui/ReplacedTexts.tsx.md)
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
| [`useNotebookFile`](#interface-useNotebookFile) | function | ×1 | ×1 | Load, save and follow the notebook file at `path`. A new `path` is a rename and does not reload. | `src/frontend/features/notebook/useNotebookFile.ts:78-203` |
| [`NOTEBOOK_SAVE_DELAY_MS`](#interface-NOTEBOOK_SAVE_DELAY_MS) | constant | ×0 | ×0 | Quiet time after the last change before it is saved. | `src/frontend/features/notebook/useNotebookFile.ts:24` |
| [`NOTEBOOK_SAVE_MAX_WAIT_MS`](#interface-NOTEBOOK_SAVE_MAX_WAIT_MS) | constant | ×0 | ×0 | Longest a change waits for that quiet, so a cell streaming output keeps saving. | `src/frontend/features/notebook/useNotebookFile.ts:26` |

<a id="interface-useNotebookFile"></a>

**`useNotebookFile`** · `src/frontend/features/notebook/useNotebookFile.ts:78-203` · function · ×1 files · ×1 uses

```ts
export function useNotebookFile(path: string)
```

Load, save and follow the notebook file at `path`. A new `path` is a rename and does not reload.

- `initial`: the notebook to create the editor from, null while loading. Later changes only reach the bound model
- `bindModel`: hands over the editor's model, whose changes are then saved by themselves, or null when it goes away
- `save`: writes at once, resolves false when that failed
- `isRefusedAsGone`: whether the last failed save was refused because the file is gone
- Unmounting saves what is not stored yet. Typed text that is lost then is offered in a message of `ReplacedTexts`

<a id="interface-NOTEBOOK_SAVE_DELAY_MS"></a>

**`NOTEBOOK_SAVE_DELAY_MS`** · `src/frontend/features/notebook/useNotebookFile.ts:24` · constant · ×0 files · ×0 uses

```ts
export const NOTEBOOK_SAVE_DELAY_MS
```

Quiet time after the last change before it is saved.

<a id="interface-NOTEBOOK_SAVE_MAX_WAIT_MS"></a>

**`NOTEBOOK_SAVE_MAX_WAIT_MS`** · `src/frontend/features/notebook/useNotebookFile.ts:26` · constant · ×0 files · ×0 uses

```ts
export const NOTEBOOK_SAVE_MAX_WAIT_MS
```

Longest a change waits for that quiet, so a cell streaming output keeps saving.
