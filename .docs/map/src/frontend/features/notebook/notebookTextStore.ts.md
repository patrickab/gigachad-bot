# `src/frontend/features/notebook/notebookTextStore.ts`

Links an open notebook to its Neovim session: pushes the notebook's text out and takes saved text back in.

Each host of a notebook editor creates its own store, also where no Neovim runs, as in the file panel; the workbench makes a new one when another notebook opens in its tab. The notebook editor binds its live model while loaded, and the Neovim side follows text changes, saves edited text and asks to run a cell. The notebook model stays the single source of truth, the text is only a projection of it.

Consumes:
- The live notebook model with its save and run callbacks, and optionally one telling whether the file is gone, bound by the notebook editor
- The percent text conversion in `notebookText.ts`

Provides:
- A React-subscribable state with the buffer extension and the text last handed to Neovim
- Debounced text updates to followers when the model changes
- A save that applies the text, persists the notebook and resolves with the text as stored
- Whether the last save failed because the file is gone, so the notebook model holds text that was not stored

Invariants:
- A save is refused when the notebook's text changed since it was handed out, applying it would silently revert that change
- The state object keeps its identity until it changes, as `useSyncExternalStore` needs
- The recorded text is updated before persisting, so Neovim's own save is not pushed back to it

State:
- The bound model, last saved text, gone-file flag, followers and debounce timer, in the closure of each store

Facts:
- Running a cell by line uses the text of the last save and does nothing before the first one
- The model is watched only while it is bound and someone follows
- The extension falls back to `.py` when the notebook's language metadata has none the backend accepts
- A refused save pushes the current text to followers before it throws
- The gone-file flag is cleared by the next save call or a new bind, not by an unbind
- The accepted extensions must agree with `_NOTEBOOK_TEXT` of `backend/routes/neovim.py`; `tests/support/notebook_text_cases.json` holds the cases, which also cover the cell marker rule of `notebookText.ts`

## Directory

- [`src/frontend/features/notebook/`](../notebook.md)

## Imports

- [`src/frontend/features/notebook/notebookSync.ts`](notebookSync.ts.md)
- [`src/frontend/features/notebook/notebookText.ts`](notebookText.ts.md)

## Imported by

- [`src/frontend/features/editor/RootFileView.tsx`](../editor/RootFileView.tsx.md)
- [`src/frontend/features/notebook/NotebookDocument.tsx`](NotebookDocument.tsx.md)
- [`src/frontend/features/notebook/NotebookEditor.tsx`](NotebookEditor.tsx.md)
- [`src/frontend/features/workbench/NotebookWorkbench.tsx`](../workbench/NotebookWorkbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NotebookTextStore`](#interface-NotebookTextStore) | interface | ×2 | ×2 |  | `src/frontend/features/notebook/notebookTextStore.ts:18-32` |
| [`createNotebookTextStore`](#interface-createNotebookTextStore) | function | ×2 | ×3 |  | `src/frontend/features/notebook/notebookTextStore.ts:48-147` |
| [`NOTEBOOK_TEXT_DELAY_MS`](#interface-NOTEBOOK_TEXT_DELAY_MS) | constant | ×0 | ×0 | Quiet time after a model change before followers get the new text. | `src/frontend/features/notebook/notebookTextStore.ts:6` |
| [`NotebookTextState`](#interface-NotebookTextState) | interface | ×0 | ×0 |  | `src/frontend/features/notebook/notebookTextStore.ts:11-16` |

<a id="interface-NotebookTextStore"></a>

**`NotebookTextStore`** · `src/frontend/features/notebook/notebookTextStore.ts:18-32` · interface · ×2 files · ×2 uses

```ts
export interface NotebookTextStore
```

<a id="interface-createNotebookTextStore"></a>

**`createNotebookTextStore`** · `src/frontend/features/notebook/notebookTextStore.ts:48-147` · function · ×2 files · ×3 uses

```ts
export function createNotebookTextStore(): NotebookTextStore
```

<a id="interface-NOTEBOOK_TEXT_DELAY_MS"></a>

**`NOTEBOOK_TEXT_DELAY_MS`** · `src/frontend/features/notebook/notebookTextStore.ts:6` · constant · ×0 files · ×0 uses

```ts
export const NOTEBOOK_TEXT_DELAY_MS
```

Quiet time after a model change before followers get the new text.

<a id="interface-NotebookTextState"></a>

**`NotebookTextState`** · `src/frontend/features/notebook/notebookTextStore.ts:11-16` · interface · ×0 files · ×0 uses

```ts
export interface NotebookTextState
```
