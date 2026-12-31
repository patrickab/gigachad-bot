# `src/frontend/features/notebook/notebookSync.ts`

Reads and writes notebook files, merges disk changes into the open notebook and finds typed lines that got lost.

Agents, Neovim or git can change a notebook file while it is open. This pure logic does a three-way merge between the last stored notebook, the editor's and the incoming one, produces file text in Jupyter's own format, so that saving a notebook Jupyter wrote causes little noise in diffs, and tells which typed cell lines a stored notebook lacks. The file hook and the Neovim text conversion are built on it.

Consumes:
- nbformat JSON, where multi-line text is a string or a list of lines
- A structural description of the `@jupyter/ydoc` 4.x shared notebook, which the real model must satisfy

Provides:
- A byte-for-byte round trip of an unedited notebook in Jupyter's layout (1-space indent, trailing newline) when the stored original is passed to the serializer, except for numbers JavaScript prints differently, such as `1.0` or integers beyond 2^53
- A comparison form that is equal for the same data whatever the key order or line lists
- Merge policy per cell field and metadata key: an edit only the editor made stays, else the file's value wins
- Changes applied to the model outside the user's undo stack
- The source lines typed since the last stored notebook that another stored one lacks, one text per cell, for the message about lost text
- The longest common subsequence that the Neovim text conversion also matches cells with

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
- Lost text covers only the source of cells the editor still has, not deleted cells, outputs or metadata; without unique ids in all three notebooks their sources are compared as one joined text
- Comparing lines takes quadratic memory, so the common start and end are cut off first

## Directory

- [`src/frontend/features/notebook/`](../notebook.md)

## Imports

- [`src/frontend/lib/domain/canvasDocument.ts`](../../lib/domain/canvasDocument.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/notebook/NotebookEditor.tsx`](NotebookEditor.tsx.md)
- [`src/frontend/features/notebook/notebookText.ts`](notebookText.ts.md)
- [`src/frontend/features/notebook/notebookTextStore.ts`](notebookTextStore.ts.md)
- [`src/frontend/features/notebook/useNotebookFile.ts`](useNotebookFile.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SharedNotebookLike`](#interface-SharedNotebookLike) | interface | ×4 | ×13 | The part of a `@jupyter/ydoc` `YNotebook` the app uses. | `src/frontend/features/notebook/notebookSync.ts:46-65` |
| [`notebookOf`](#interface-notebookOf) | function | ×3 | ×6 |  | `src/frontend/features/notebook/notebookSync.ts:479-481` |
| [`IndexPair`](#interface-IndexPair) | type | ×1 | ×7 |  | `src/frontend/features/notebook/notebookSync.ts:483` |
| [`NotebookCellContent`](#interface-NotebookCellContent) | interface | ×1 | ×2 | One nbformat cell. `source` and the text of outputs are one string or the file's list of lines. | `src/frontend/features/notebook/notebookSync.ts:13-22` |
| [`NotebookContent`](#interface-NotebookContent) | interface | ×1 | ×3 |  | `src/frontend/features/notebook/notebookSync.ts:24-29` |
| [`applyIncomingNotebook`](#interface-applyIncomingNotebook) | function | ×1 | ×2 | Merge the stored notebook `incoming` into `model`, whose last stored notebook was `base`. | `src/frontend/features/notebook/notebookSync.ts:475-477` |
| [`applyNotebookOps`](#interface-applyNotebookOps) | function | ×1 | ×1 | Apply `ops` to `model`, outside the undo stack. | `src/frontend/features/notebook/notebookSync.ts:441-472` |
| [`diffMatchedNotebooks`](#interface-diffMatchedNotebooks) | function | ×1 | ×1 | The changes that merge the stored notebook `incoming` into the editor's `current`, both descended from `base`. | `src/frontend/features/notebook/notebookSync.ts:326-409` |
| [`longestCommonSubsequence`](#interface-longestCommonSubsequence) | function | ×1 | ×2 | Longest common subsequence of `a[aFrom, aTo)` and `b[bFrom, bTo)` as index pairs in order. | `src/frontend/features/notebook/notebookSync.ts:486-501` |
| [`lostCellTexts`](#interface-lostCellTexts) | function | ×1 | ×2 | The lines the user typed since `base` that `stored` lacks, one text per cell of `current` that has any. Without unique… | `src/frontend/features/notebook/notebookSync.ts:525-539` |
| [`normalizeNotebook`](#interface-normalizeNotebook) | function | ×1 | ×3 | A text of `content` for comparisons, equal for notebooks that hold the same data. | `src/frontend/features/notebook/notebookSync.ts:248-250` |
| [`parseNotebook`](#interface-parseNotebook) | function | ×1 | ×1 | Blank text is an empty notebook, anything else that is not a notebook throws. | `src/frontend/features/notebook/notebookSync.ts:95-104` |
| [`rejoinNotebook`](#interface-rejoinNotebook) | function | ×1 | ×1 | A copy of the notebook with `source` and text outputs as strings. | `src/frontend/features/notebook/notebookSync.ts:123-131` |
| [`serializeNotebook`](#interface-serializeNotebook) | function | ×1 | ×1 | The file text of `content` in the format Jupyter writes. What equals `original`, the notebook as last stored, keeps its… | `src/frontend/features/notebook/notebookSync.ts:236-245` |
| [`CellKeys`](#interface-CellKeys) | interface | ×0 | ×0 | A key per cell of each notebook, unique within it: cells with the same key are the same cell. | `src/frontend/features/notebook/notebookSync.ts:300-304` |
| [`JsonObject`](#interface-JsonObject) | type | ×0 | ×0 |  | `src/frontend/features/notebook/notebookSync.ts:10` |
| [`JsonValue`](#interface-JsonValue) | type | ×0 | ×0 |  | `src/frontend/features/notebook/notebookSync.ts:9` |
| [`NotebookOp`](#interface-NotebookOp) | type | ×0 | ×0 | One change to a live notebook. In a list each `index` holds once the ops before it are applied, those of the structure… | `src/frontend/features/notebook/notebookSync.ts:68-76` |
| [`SharedCellLike`](#interface-SharedCellLike) | interface | ×0 | ×0 | The part of a `@jupyter/ydoc` cell the app uses. | `src/frontend/features/notebook/notebookSync.ts:32-43` |
| [`diffNotebook`](#interface-diffNotebook) | function | ×0 | ×0 | `diffMatchedNotebooks` with the cells matched by id, or by position when one of the notebooks lacks unique ids. | `src/frontend/features/notebook/notebookSync.ts:307-317` |
| [`setCellSource`](#interface-setCellSource) | function | ×0 | ×0 | Replace the text of `cell`, touching only the span that differs so a cursor elsewhere in the cell stays put. | `src/frontend/features/notebook/notebookSync.ts:412-433` |
| [`splitLines`](#interface-splitLines) | function | ×0 | ×0 |  | `src/frontend/features/notebook/notebookSync.ts:85-87` |

<a id="interface-SharedNotebookLike"></a>

**`SharedNotebookLike`** · `src/frontend/features/notebook/notebookSync.ts:46-65` · interface · ×4 files · ×13 uses

```ts
export interface SharedNotebookLike
```

The part of a `@jupyter/ydoc` `YNotebook` the app uses.

<a id="interface-notebookOf"></a>

**`notebookOf`** · `src/frontend/features/notebook/notebookSync.ts:479-481` · function · ×3 files · ×6 uses

```ts
export function notebookOf(model: SharedNotebookLike): NotebookContent
```

<a id="interface-IndexPair"></a>

**`IndexPair`** · `src/frontend/features/notebook/notebookSync.ts:483` · type · ×1 files · ×7 uses

```ts
export type IndexPair
```

<a id="interface-NotebookCellContent"></a>

**`NotebookCellContent`** · `src/frontend/features/notebook/notebookSync.ts:13-22` · interface · ×1 files · ×2 uses

```ts
export interface NotebookCellContent
```

One nbformat cell. `source` and the text of outputs are one string or the file's list of lines.

<a id="interface-NotebookContent"></a>

**`NotebookContent`** · `src/frontend/features/notebook/notebookSync.ts:24-29` · interface · ×1 files · ×3 uses

```ts
export interface NotebookContent
```

<a id="interface-applyIncomingNotebook"></a>

**`applyIncomingNotebook`** · `src/frontend/features/notebook/notebookSync.ts:475-477` · function · ×1 files · ×2 uses

```ts
export function applyIncomingNotebook(model: SharedNotebookLike, base: NotebookContent, incoming: NotebookContent): void
```

Merge the stored notebook `incoming` into `model`, whose last stored notebook was `base`.

<a id="interface-applyNotebookOps"></a>

**`applyNotebookOps`** · `src/frontend/features/notebook/notebookSync.ts:441-472` · function · ×1 files · ×1 uses

```ts
export function applyNotebookOps(model: SharedNotebookLike, ops: readonly NotebookOp[]): void
```

Apply `ops` to `model`, outside the undo stack.

<a id="interface-diffMatchedNotebooks"></a>

**`diffMatchedNotebooks`** · `src/frontend/features/notebook/notebookSync.ts:326-409` · function · ×1 files · ×1 uses

```ts
export function diffMatchedNotebooks(base: NotebookContent, current: NotebookContent, incoming: NotebookContent, keys: CellKeys): NotebookOp[]
```

The changes that merge the stored notebook `incoming` into the editor's `current`, both descended from `base`.

A value both sides changed takes the one of `incoming`. Exceptions:
- A cell only the editor added stays, one only the editor deleted stays deleted unless `incoming` changed it
- The editor's cell order stays unless `incoming` moved a cell

<a id="interface-longestCommonSubsequence"></a>

**`longestCommonSubsequence`** · `src/frontend/features/notebook/notebookSync.ts:486-501` · function · ×1 files · ×2 uses

```ts
export function longestCommonSubsequence<A, B>(a: A[], b: B[], [aFrom, aTo, bFrom, bTo]: number[], equal: (x: A, y: B) => boolean): IndexPair[]
```

Longest common subsequence of `a[aFrom, aTo)` and `b[bFrom, bTo)` as index pairs in order.

<a id="interface-lostCellTexts"></a>

**`lostCellTexts`** · `src/frontend/features/notebook/notebookSync.ts:525-539` · function · ×1 files · ×2 uses

```ts
export function lostCellTexts(base: NotebookContent, current: NotebookContent, stored: NotebookContent): string[]
```

The lines the user typed since `base` that `stored` lacks, one text per cell of `current` that has any.
Without unique ids in all three notebooks their cells are compared as one text, as an added cell shifts the positions.

<a id="interface-normalizeNotebook"></a>

**`normalizeNotebook`** · `src/frontend/features/notebook/notebookSync.ts:248-250` · function · ×1 files · ×3 uses

```ts
export function normalizeNotebook(content: NotebookContent, original?: NotebookContent): string
```

A text of `content` for comparisons, equal for notebooks that hold the same data.

<a id="interface-parseNotebook"></a>

**`parseNotebook`** · `src/frontend/features/notebook/notebookSync.ts:95-104` · function · ×1 files · ×1 uses

```ts
export function parseNotebook(text: string): NotebookContent
```

Blank text is an empty notebook, anything else that is not a notebook throws.

<a id="interface-rejoinNotebook"></a>

**`rejoinNotebook`** · `src/frontend/features/notebook/notebookSync.ts:123-131` · function · ×1 files · ×1 uses

```ts
export function rejoinNotebook(content: NotebookContent): NotebookContent
```

A copy of the notebook with `source` and text outputs as strings.

<a id="interface-serializeNotebook"></a>

**`serializeNotebook`** · `src/frontend/features/notebook/notebookSync.ts:236-245` · function · ×1 files · ×1 uses

```ts
export function serializeNotebook(content: NotebookContent, original?: NotebookContent): string
```

The file text of `content` in the format Jupyter writes. What equals `original`, the notebook as last stored, keeps its style,
so an unedited notebook round trips byte for byte.

<a id="interface-CellKeys"></a>

**`CellKeys`** · `src/frontend/features/notebook/notebookSync.ts:300-304` · interface · ×0 files · ×0 uses

```ts
export interface CellKeys
```

A key per cell of each notebook, unique within it: cells with the same key are the same cell.

<a id="interface-JsonObject"></a>

**`JsonObject`** · `src/frontend/features/notebook/notebookSync.ts:10` · type · ×0 files · ×0 uses

```ts
export type JsonObject
```

<a id="interface-JsonValue"></a>

**`JsonValue`** · `src/frontend/features/notebook/notebookSync.ts:9` · type · ×0 files · ×0 uses

```ts
export type JsonValue
```

<a id="interface-NotebookOp"></a>

**`NotebookOp`** · `src/frontend/features/notebook/notebookSync.ts:68-76` · type · ×0 files · ×0 uses

```ts
export type NotebookOp
```

One change to a live notebook. In a list each `index` holds once the ops before it are applied, those of the structure come first.

<a id="interface-SharedCellLike"></a>

**`SharedCellLike`** · `src/frontend/features/notebook/notebookSync.ts:32-43` · interface · ×0 files · ×0 uses

```ts
export interface SharedCellLike
```

The part of a `@jupyter/ydoc` cell the app uses.

<a id="interface-diffNotebook"></a>

**`diffNotebook`** · `src/frontend/features/notebook/notebookSync.ts:307-317` · function · ×0 files · ×0 uses

```ts
export function diffNotebook(base: NotebookContent, current: NotebookContent, incoming: NotebookContent): NotebookOp[]
```

`diffMatchedNotebooks` with the cells matched by id, or by position when one of the notebooks lacks unique ids.

<a id="interface-setCellSource"></a>

**`setCellSource`** · `src/frontend/features/notebook/notebookSync.ts:412-433` · function · ×0 files · ×0 uses

```ts
export function setCellSource(cell: Pick<SharedCellLike, "getSource" | "updateSource">, value: string): void
```

Replace the text of `cell`, touching only the span that differs so a cursor elsewhere in the cell stays put.

<a id="interface-splitLines"></a>

**`splitLines`** · `src/frontend/features/notebook/notebookSync.ts:85-87` · function · ×0 files · ×0 uses

```ts
export function splitLines(text: string): string[]
```
