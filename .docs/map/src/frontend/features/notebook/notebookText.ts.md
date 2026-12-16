# `src/frontend/features/notebook/notebookText.ts`

The notebook as one plain text in the percent format (`# %%` markers), what Neovim edits, and the way back to the model.

## Directory

- [`src/frontend/features/notebook/`](../notebook.md)

## Imports

- [`src/frontend/features/notebook/notebookSync.ts`](notebookSync.ts.md)

## Imported by

- [`src/frontend/features/notebook/notebookTextStore.ts`](notebookTextStore.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`applyNotebookText`](#interface-applyNotebookText) | function | ×1 | ×1 | Make `model` hold the cells of the percent `text`: matched cells keep their id, metadata, outputs and execution count… | `src/frontend/features/notebook/notebookText.ts:188-203` |
| [`cellAtLine`](#interface-cellAtLine) | function | ×1 | ×1 | Index of the cell of `text` that holds the 1-based `line` (its marker or body), 0 before the first marker, null when… | `src/frontend/features/notebook/notebookText.ts:102-108` |
| [`modelText`](#interface-modelText) | function | ×1 | ×5 | Percent text of the live model, from its cells' sources only. | `src/frontend/features/notebook/notebookText.ts:47-49` |
| [`TextCell`](#interface-TextCell) | interface | ×0 | ×0 | One cell of the text. | `src/frontend/features/notebook/notebookText.ts:15-18` |
| [`notebookToText`](#interface-notebookToText) | function | ×0 | ×0 | Percent text of `cells` (nbformat cells or model cells, `source` string or string[]). | `src/frontend/features/notebook/notebookText.ts:37-44` |
| [`parseNotebookText`](#interface-parseNotebookText) | function | ×0 | ×0 | The cells of a percent text. Text before the first marker is a code cell when it is not blank. | `src/frontend/features/notebook/notebookText.ts:97-99` |

<a id="interface-applyNotebookText"></a>

**`applyNotebookText`** · `src/frontend/features/notebook/notebookText.ts:188-203` · function · ×1 files · ×1 uses

```ts
export function applyNotebookText(model: SharedNotebookLike, text: string): void
```

Make `model` hold the cells of the percent `text`: matched cells keep their id, metadata, outputs and execution count and take the new source,
the others are deleted or inserted, in the text's order. A matched cell whose source the text did not change (it equals the cell's own
round trip through the text, which drops trailing blank lines) keeps its source byte for byte.

<a id="interface-cellAtLine"></a>

**`cellAtLine`** · `src/frontend/features/notebook/notebookText.ts:102-108` · function · ×1 files · ×1 uses

```ts
export function cellAtLine(text: string, line: number): number | null
```

Index of the cell of `text` that holds the 1-based `line` (its marker or body), 0 before the first marker, null when the text has no cells.

<a id="interface-modelText"></a>

**`modelText`** · `src/frontend/features/notebook/notebookText.ts:47-49` · function · ×1 files · ×5 uses

```ts
export function modelText(model: SharedNotebookLike): string
```

Percent text of the live model, from its cells' sources only.

<a id="interface-TextCell"></a>

**`TextCell`** · `src/frontend/features/notebook/notebookText.ts:15-18` · interface · ×0 files · ×0 uses

```ts
export interface TextCell
```

One cell of the text.

<a id="interface-notebookToText"></a>

**`notebookToText`** · `src/frontend/features/notebook/notebookText.ts:37-44` · function · ×0 files · ×0 uses

```ts
export function notebookToText(cells: readonly CellSource[]): string
```

Percent text of `cells` (nbformat cells or model cells, `source` string or string[]).

<a id="interface-parseNotebookText"></a>

**`parseNotebookText`** · `src/frontend/features/notebook/notebookText.ts:97-99` · function · ×0 files · ×0 uses

```ts
export function parseNotebookText(text: string): TextCell[]
```

The cells of a percent text. Text before the first marker is a code cell when it is not blank.
