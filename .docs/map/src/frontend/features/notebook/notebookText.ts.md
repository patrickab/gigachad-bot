# `src/frontend/features/notebook/notebookText.ts`

Converts a notebook to one plain text with `# %%` cell markers for Neovim, and applies edited text back.

Neovim edits a notebook as a single script in the percent format, which leaves out the outputs. On the way back the text's cells are matched to the existing ones, so that a lightly edited cell and an unedited cell moved elsewhere keep their outputs, id and metadata.

Consumes:
- The merge and apply operations of `notebookSync.ts`, given which cells match, to turn the new cell list into model changes

Provides:
- The percent text of the live model
- The cell index for a line of the text, used to run the cell under the cursor
- Cells untouched in the text keep their source byte for byte, though the text drops their trailing blank lines; a code cell holding a marker-like line is the exception, it is split

Invariants:
- The marker rule must agree with `is_marker` of `neovim_setup.lua`; `tests/support/notebook_text_cases.json` holds the cases both sides are tested against
- Lines of markdown and raw cells are always commented, so they never read as a marker or a blank line: one starting with a marker's `%%` is written `#%%`

Facts:
- A code line that looks like a marker splits its cell on the first save: the first part keeps id, metadata and outputs, the other parts become new cells, and later saves change nothing
- Matching compares the text's cells with the parts each model cell reads back as, not with the model's cells, so a split-off part never takes the outputs of a real cell
- Matching runs in four steps: identical cells in order, identical cells anywhere, same-type cells with at least half their lines in common, then same-type cells at the same place in gaps of equal size
- A cell that is both moved past an unchanged cell and edited in one save is replaced by a new one without outputs, as the last two steps only look between the cells matched in order
- Non-blank text before the first marker becomes a code cell

## Directory

- [`src/frontend/features/notebook/`](../notebook.md)

## Imports

- [`src/frontend/features/notebook/notebookSync.ts`](notebookSync.ts.md)

## Imported by

- [`src/frontend/features/notebook/notebookTextStore.ts`](notebookTextStore.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`applyNotebookText`](#interface-applyNotebookText) | function | ×1 | ×1 | Make `model` hold the cells of `text`, in its order. A cell that stays, moves or is edited keeps its id, metadata and… | `src/frontend/features/notebook/notebookText.ts:175-194` |
| [`cellAtLine`](#interface-cellAtLine) | function | ×1 | ×1 | Index of the cell of `text` that holds the 1-based `line` (its marker or body), 0 before the first marker, null when… | `src/frontend/features/notebook/notebookText.ts:82-88` |
| [`modelText`](#interface-modelText) | function | ×1 | ×5 |  | `src/frontend/features/notebook/notebookText.ts:39-41` |
| [`TextCell`](#interface-TextCell) | interface | ×0 | ×0 |  | `src/frontend/features/notebook/notebookText.ts:9-12` |
| [`notebookToText`](#interface-notebookToText) | function | ×0 | ×0 |  | `src/frontend/features/notebook/notebookText.ts:30-37` |
| [`parseNotebookText`](#interface-parseNotebookText) | function | ×0 | ×0 | The cells of a percent text. Text before the first marker is a code cell when it is not blank. | `src/frontend/features/notebook/notebookText.ts:77-79` |

<a id="interface-applyNotebookText"></a>

**`applyNotebookText`** · `src/frontend/features/notebook/notebookText.ts:175-194` · function · ×1 files · ×1 uses

```ts
export function applyNotebookText(model: SharedNotebookLike, text: string): void
```

Make `model` hold the cells of `text`, in its order. A cell that stays, moves or is edited keeps its id, metadata and outputs,
one the text splits keeps them on its first part.

<a id="interface-cellAtLine"></a>

**`cellAtLine`** · `src/frontend/features/notebook/notebookText.ts:82-88` · function · ×1 files · ×1 uses

```ts
export function cellAtLine(text: string, line: number): number | null
```

Index of the cell of `text` that holds the 1-based `line` (its marker or body), 0 before the first marker, null when the text has no cells.

<a id="interface-modelText"></a>

**`modelText`** · `src/frontend/features/notebook/notebookText.ts:39-41` · function · ×1 files · ×5 uses

```ts
export function modelText(model: SharedNotebookLike): string
```

<a id="interface-TextCell"></a>

**`TextCell`** · `src/frontend/features/notebook/notebookText.ts:9-12` · interface · ×0 files · ×0 uses

```ts
export interface TextCell
```

<a id="interface-notebookToText"></a>

**`notebookToText`** · `src/frontend/features/notebook/notebookText.ts:30-37` · function · ×0 files · ×0 uses

```ts
export function notebookToText(cells: readonly CellSource[]): string
```

<a id="interface-parseNotebookText"></a>

**`parseNotebookText`** · `src/frontend/features/notebook/notebookText.ts:77-79` · function · ×0 files · ×0 uses

```ts
export function parseNotebookText(text: string): TextCell[]
```

The cells of a percent text. Text before the first marker is a code cell when it is not blank.
