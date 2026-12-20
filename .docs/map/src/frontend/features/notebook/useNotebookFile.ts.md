# `src/frontend/features/notebook/useNotebookFile.ts`

Loads, saves and follows one notebook file, with debounced saves of the editor's shared model.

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
| [`useNotebookFile`](#interface-useNotebookFile) | function | ×1 | ×1 | Load, save and follow one notebook file. The notebook editor owns the content once it runs: `initial` is for its first… | `src/frontend/features/notebook/useNotebookFile.ts:71-149` |
| [`NOTEBOOK_SAVE_DELAY_MS`](#interface-NOTEBOOK_SAVE_DELAY_MS) | constant | ×0 | ×0 | Quiet time after the last model change before it is saved. | `src/frontend/features/notebook/useNotebookFile.ts:21` |
| [`NOTEBOOK_SAVE_MAX_WAIT_MS`](#interface-NOTEBOOK_SAVE_MAX_WAIT_MS) | constant | ×0 | ×0 | Longest a changed model waits for that quiet, so a cell streaming output keeps saving. | `src/frontend/features/notebook/useNotebookFile.ts:23` |

<a id="interface-useNotebookFile"></a>

**`useNotebookFile`** · `src/frontend/features/notebook/useNotebookFile.ts:71-149` · function · ×1 files · ×1 uses

```ts
export function useNotebookFile(path: string)
```

Load, save and follow one notebook file. The notebook editor owns the content once it runs: `initial` is for its first render only.

- `initial` is the file's notebook with text as strings, null while loading. A blank file loads as an empty notebook, any other file that does not parse sets `error`
- `bindModel` gives the hook the editor's shared model (`null` when it goes away, which saves what is pending). Changes to it save after `NOTEBOOK_SAVE_DELAY_MS` of quiet,
  in the file's own style, and a save that would not change the file does not write
- `save` writes at once (Ctrl+S, Neovim) and resolves false when that failed. A failed save of either kind sets `saveError` until the next one succeeds
- Changes written on disk by anyone else are merged into the bound model (`applyIncomingNotebook`), this hook's own writes are ignored when they echo back
- A new `path` (rename) moves the reads and writes to it without a reload. `reload` retries a failed load

Load, echo guard, follow and the ordering of saves and reads are `useRootFileDocument`'s, the debounce is `useDebouncedCall`'s. What is left here is the model: when to save it and how a disk change merges into it.

<a id="interface-NOTEBOOK_SAVE_DELAY_MS"></a>

**`NOTEBOOK_SAVE_DELAY_MS`** · `src/frontend/features/notebook/useNotebookFile.ts:21` · constant · ×0 files · ×0 uses

```ts
export const NOTEBOOK_SAVE_DELAY_MS
```

Quiet time after the last model change before it is saved.

<a id="interface-NOTEBOOK_SAVE_MAX_WAIT_MS"></a>

**`NOTEBOOK_SAVE_MAX_WAIT_MS`** · `src/frontend/features/notebook/useNotebookFile.ts:23` · constant · ×0 files · ×0 uses

```ts
export const NOTEBOOK_SAVE_MAX_WAIT_MS
```

Longest a changed model waits for that quiet, so a cell streaming output keeps saving.
