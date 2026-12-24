# `src/frontend/features/notebook/notebookSync.ts`

Reads and writes notebook file text, and merges a change made on disk into the notebook open in the editor.

Agents, Neovim or git can change a notebook file while it is open. This pure logic does a three-way merge between the last stored notebook, the editor's and the incoming one, and produces file text in Jupyter's own format, so that saving a notebook Jupyter wrote causes little noise in diffs. The file hook and the Neovim text conversion are built on it.

Consumes:
- nbformat JSON, where multi-line text is a string or a list of lines
- A structural description of the `@jupyter/ydoc` 4.x shared notebook, which the real model must satisfy

Provides:
- A byte-for-byte round trip of an unedited notebook in Jupyter's layout (1-space indent, trailing newline) when the stored original is passed to the serializer, except for numbers JavaScript prints differently, such as `1.0` or integers beyond 2^53
- A comparison form that is equal for the same data whatever the key order or line lists
- Merge policy per cell field and metadata key: an edit only the editor made stays, else the file's value wins
- Changes applied to the model outside the user's undo stack

Invariants:
- Never imports `@jupyter/ydoc` or `@jupyterlab/*`
- Operations apply in order and each index is valid at that moment: deletes, then inserts and moves, then fields at final positions
- Each structural change is its own transaction, because the model refreshes its cell list only when a transaction ends
- Line splitting follows Python's `splitlines(True)`, which nbformat writes with

Facts:
- Cells match by id only if all three notebooks have unique ids, else by position, where an inserted cell shifts the matching
- A cell the file deleted is deleted even if the editor changed it
- A cell whose type or attachments the file changed is replaced whole, since the merge has no operation that changes those in place
- The `trusted` and `editable` cell metadata and output `transient` come from the UI or library and are kept out of the file, `editable` unless the stored cell had it
- Only the Yjs document's `update` event sees every change: the notebook's own `changed` signal misses cell sources, outputs and execution counts

## Directory

- [`src/frontend/features/notebook/`](../notebook.md)

## Imports

- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/notebook/NotebookEditor.tsx`](NotebookEditor.tsx.md)
- [`src/frontend/features/notebook/notebookText.ts`](notebookText.ts.md)
- [`src/frontend/features/notebook/notebookTextStore.ts`](notebookTextStore.ts.md)
- [`src/frontend/features/notebook/useNotebookFile.ts`](useNotebookFile.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SharedNotebookLike`](#interface-SharedNotebookLike) | interface | ×4 | ×12 | The `@jupyter/ydoc` `YNotebook` members this file uses. | `src/frontend/features/notebook/notebookSync.ts:52-70` |
| [`notebookOf`](#interface-notebookOf) | function | ×3 | ×3 | The notebook `model` holds right now. | `src/frontend/features/notebook/notebookSync.ts:512-514` |
| [`NotebookContent`](#interface-NotebookContent) | interface | ×2 | ×4 |  | `src/frontend/features/notebook/notebookSync.ts:25-30` |
| [`NotebookCellContent`](#interface-NotebookCellContent) | interface | ×1 | ×2 | One nbformat cell. `source` and the text of outputs are a string (rejoined) or the file's list of lines. | `src/frontend/features/notebook/notebookSync.ts:14-23` |
| [`applyIncomingNotebook`](#interface-applyIncomingNotebook) | function | ×1 | ×2 | Merge `incoming` into `model` (see `diffNotebook`), where `base` is the notebook the model last matched on disk. | `src/frontend/features/notebook/notebookSync.ts:507-509` |
| [`applyNotebookOps`](#interface-applyNotebookOps) | function | ×1 | ×1 | Apply `diffNotebook`'s changes to `model`, outside the undo stack. | `src/frontend/features/notebook/notebookSync.ts:474-504` |
| [`diffNotebook`](#interface-diffNotebook) | function | ×1 | ×1 | Merge a notebook written on disk (`incoming`) into what the editor shows (`current`), knowing what the editor started… | `src/frontend/features/notebook/notebookSync.ts:347-437` |
| [`normalizeNotebook`](#interface-normalizeNotebook) | function | ×1 | ×3 | A single-line text of `content` that is equal for notebooks holding the same data, whatever their key order or lists of… | `src/frontend/features/notebook/notebookSync.ts:285-287` |
| [`parseNotebook`](#interface-parseNotebook) | function | ×1 | ×1 | Parse notebook text. Blank text (a new empty file) is an empty notebook, anything else that is not a notebook throws. | `src/frontend/features/notebook/notebookSync.ts:128-137` |
| [`rejoinNotebook`](#interface-rejoinNotebook) | function | ×1 | ×1 | The notebook as nbformat readers hold it: `source` and text outputs as strings. A copy, the input stays untouched. | `src/frontend/features/notebook/notebookSync.ts:156-164` |
| [`serializeNotebook`](#interface-serializeNotebook) | function | ×1 | ×1 | The file text of `content` in the format Jupyter writes: 1-space indent, sorted keys, text as lines, a trailing… | `src/frontend/features/notebook/notebookSync.ts:273-282` |
| [`JsonObject`](#interface-JsonObject) | type | ×0 | ×0 |  | `src/frontend/features/notebook/notebookSync.ts:11` |
| [`JsonValue`](#interface-JsonValue) | type | ×0 | ×0 |  | `src/frontend/features/notebook/notebookSync.ts:10` |
| [`NotebookOp`](#interface-NotebookOp) | type | ×0 | ×0 | One change to a live notebook. Ops apply in order and every `index` is valid at that moment: first the structure… | `src/frontend/features/notebook/notebookSync.ts:76-84` |
| [`SharedCellLike`](#interface-SharedCellLike) | interface | ×0 | ×0 | The `@jupyter/ydoc` `YCodeCell`, `YMarkdownCell` and `YRawCell` members this file uses. | `src/frontend/features/notebook/notebookSync.ts:33-44` |
| [`setCellSource`](#interface-setCellSource) | function | ×0 | ×0 | Replace the text of `cell` with `value`, touching only the span that differs so a cursor elsewhere in the cell stays… | `src/frontend/features/notebook/notebookSync.ts:440-461` |
| [`splitLines`](#interface-splitLines) | function | ×0 | ×0 |  | `src/frontend/features/notebook/notebookSync.ts:118-120` |

<a id="interface-SharedNotebookLike"></a>

**`SharedNotebookLike`** · `src/frontend/features/notebook/notebookSync.ts:52-70` · interface · ×4 files · ×12 uses

```ts
export interface SharedNotebookLike
```

The `@jupyter/ydoc` `YNotebook` members this file uses.

`ydoc` is `YDocument.ydoc`, the Yjs document. Its `update` event is the only signal that sees every change: `YNotebook.changed` reports the cell list,
the notebook metadata and the dirty flag but not a cell's source, outputs or execution count (those go to each `YBaseCell.changed`).

<a id="interface-notebookOf"></a>

**`notebookOf`** · `src/frontend/features/notebook/notebookSync.ts:512-514` · function · ×3 files · ×3 uses

```ts
export function notebookOf(model: SharedNotebookLike): NotebookContent
```

The notebook `model` holds right now.

<a id="interface-NotebookContent"></a>

**`NotebookContent`** · `src/frontend/features/notebook/notebookSync.ts:25-30` · interface · ×2 files · ×4 uses

```ts
export interface NotebookContent
```

<a id="interface-NotebookCellContent"></a>

**`NotebookCellContent`** · `src/frontend/features/notebook/notebookSync.ts:14-23` · interface · ×1 files · ×2 uses

```ts
export interface NotebookCellContent
```

One nbformat cell. `source` and the text of outputs are a string (rejoined) or the file's list of lines.

<a id="interface-applyIncomingNotebook"></a>

**`applyIncomingNotebook`** · `src/frontend/features/notebook/notebookSync.ts:507-509` · function · ×1 files · ×2 uses

```ts
export function applyIncomingNotebook(model: SharedNotebookLike, base: NotebookContent, incoming: NotebookContent): void
```

Merge `incoming` into `model` (see `diffNotebook`), where `base` is the notebook the model last matched on disk.

<a id="interface-applyNotebookOps"></a>

**`applyNotebookOps`** · `src/frontend/features/notebook/notebookSync.ts:474-504` · function · ×1 files · ×1 uses

```ts
export function applyNotebookOps(model: SharedNotebookLike, ops: readonly NotebookOp[]): void
```

Apply `diffNotebook`'s changes to `model`, outside the undo stack.

A `YNotebook` updates its `cells` list when a transaction ends, so each change of the structure is its own transaction
(the next one finds the cells where the previous left them) and the field changes of the final cells share one.

<a id="interface-diffNotebook"></a>

**`diffNotebook`** · `src/frontend/features/notebook/notebookSync.ts:347-437` · function · ×1 files · ×1 uses

```ts
export function diffNotebook(base: NotebookContent, current: NotebookContent, incoming: NotebookContent): NotebookOp[]
```

Merge a notebook written on disk (`incoming`) into what the editor shows (`current`), knowing what the editor started from (`base`, the previously stored notebook).
Returns the changes to make to the editor's model, nothing when it already shows `incoming`.

Policy ("merge theirs") per value, a cell field or a metadata key:
- only the editor changed it: keep it
- only the file changed it, or both did: the file's value wins
Cells are matched by id (by position when any of the three notebooks lacks unique ids). A cell the file deleted is deleted, a cell only the editor added is kept,
a cell only the editor deleted stays deleted unless the file changed it, the file's order wins when the file moved a cell and the editor's order stays otherwise.
A cell whose type or attachments the file changed is replaced by the file's cell, a model cannot change them in place.

<a id="interface-normalizeNotebook"></a>

**`normalizeNotebook`** · `src/frontend/features/notebook/notebookSync.ts:285-287` · function · ×1 files · ×3 uses

```ts
export function normalizeNotebook(content: NotebookContent, original?: NotebookContent): string
```

A single-line text of `content` that is equal for notebooks holding the same data, whatever their key order or lists of lines. For comparisons.

<a id="interface-parseNotebook"></a>

**`parseNotebook`** · `src/frontend/features/notebook/notebookSync.ts:128-137` · function · ×1 files · ×1 uses

```ts
export function parseNotebook(text: string): NotebookContent
```

Parse notebook text. Blank text (a new empty file) is an empty notebook, anything else that is not a notebook throws.

<a id="interface-rejoinNotebook"></a>

**`rejoinNotebook`** · `src/frontend/features/notebook/notebookSync.ts:156-164` · function · ×1 files · ×1 uses

```ts
export function rejoinNotebook(content: NotebookContent): NotebookContent
```

The notebook as nbformat readers hold it: `source` and text outputs as strings. A copy, the input stays untouched.

<a id="interface-serializeNotebook"></a>

**`serializeNotebook`** · `src/frontend/features/notebook/notebookSync.ts:273-282` · function · ×1 files · ×1 uses

```ts
export function serializeNotebook(content: NotebookContent, original?: NotebookContent): string
```

The file text of `content` in the format Jupyter writes: 1-space indent, sorted keys, text as lines, a trailing newline.
`original` is the notebook as last stored (parsed, with its lists of lines): everything it does the same is written as it was, so an unedited notebook round trips byte for byte.

<a id="interface-JsonObject"></a>

**`JsonObject`** · `src/frontend/features/notebook/notebookSync.ts:11` · type · ×0 files · ×0 uses

```ts
export type JsonObject
```

<a id="interface-JsonValue"></a>

**`JsonValue`** · `src/frontend/features/notebook/notebookSync.ts:10` · type · ×0 files · ×0 uses

```ts
export type JsonValue
```

<a id="interface-NotebookOp"></a>

**`NotebookOp`** · `src/frontend/features/notebook/notebookSync.ts:76-84` · type · ×0 files · ×0 uses

```ts
export type NotebookOp
```

One change to a live notebook. Ops apply in order and every `index` is valid at that moment:
first the structure (deletes, then inserts and moves toward the target order), then the fields of the cells at their final index.

<a id="interface-SharedCellLike"></a>

**`SharedCellLike`** · `src/frontend/features/notebook/notebookSync.ts:33-44` · interface · ×0 files · ×0 uses

```ts
export interface SharedCellLike
```

The `@jupyter/ydoc` `YCodeCell`, `YMarkdownCell` and `YRawCell` members this file uses.

<a id="interface-setCellSource"></a>

**`setCellSource`** · `src/frontend/features/notebook/notebookSync.ts:440-461` · function · ×0 files · ×0 uses

```ts
export function setCellSource(cell: Pick<SharedCellLike, "getSource" | "updateSource">, value: string): void
```

Replace the text of `cell` with `value`, touching only the span that differs so a cursor elsewhere in the cell stays put. Call inside `model.transact(..., false)` to keep it out of the undo stack.

<a id="interface-splitLines"></a>

**`splitLines`** · `src/frontend/features/notebook/notebookSync.ts:118-120` · function · ×0 files · ×0 uses

```ts
export function splitLines(text: string): string[]
```
