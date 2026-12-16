# `src/frontend/features/notebook/notebookTextStore.ts`

The notebook as one plain text (percent format, `notebookText.ts`) for Neovim, held per Neovim session.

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
| [`NotebookTextStore`](#interface-NotebookTextStore) | interface | ×2 | ×2 |  | `src/frontend/features/notebook/notebookTextStore.ts:23-36` |
| [`createNotebookTextStore`](#interface-createNotebookTextStore) | function | ×2 | ×3 |  | `src/frontend/features/notebook/notebookTextStore.ts:51-145` |
| [`NOTEBOOK_TEXT_DELAY_MS`](#interface-NOTEBOOK_TEXT_DELAY_MS) | constant | ×0 | ×0 | Quiet time after a model change before followers get the new text. | `src/frontend/features/notebook/notebookTextStore.ts:11` |
| [`NotebookTextState`](#interface-NotebookTextState) | interface | ×0 | ×0 |  | `src/frontend/features/notebook/notebookTextStore.ts:16-21` |

<a id="interface-NotebookTextStore"></a>

**`NotebookTextStore`** · `src/frontend/features/notebook/notebookTextStore.ts:23-36` · interface · ×2 files · ×2 uses

```ts
export interface NotebookTextStore
```

<a id="interface-createNotebookTextStore"></a>

**`createNotebookTextStore`** · `src/frontend/features/notebook/notebookTextStore.ts:51-145` · function · ×2 files · ×3 uses

```ts
export function createNotebookTextStore(): NotebookTextStore
```

<a id="interface-NOTEBOOK_TEXT_DELAY_MS"></a>

**`NOTEBOOK_TEXT_DELAY_MS`** · `src/frontend/features/notebook/notebookTextStore.ts:11` · constant · ×0 files · ×0 uses

```ts
export const NOTEBOOK_TEXT_DELAY_MS
```

Quiet time after a model change before followers get the new text.

<a id="interface-NotebookTextState"></a>

**`NotebookTextState`** · `src/frontend/features/notebook/notebookTextStore.ts:16-21` · interface · ×0 files · ×0 uses

```ts
export interface NotebookTextState
```
