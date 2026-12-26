# `src/frontend/components/content/markdown/markdownTables.ts`

Finds the tables in a markdown source and writes edits of a cell, row or column back into it.

This is the source side of table editing: the editor on the page only knows positions, and this file turns them into text changes. Only the table lines an edit touches are rewritten.

Consumes:
- A real GitHub-flavored markdown parse, so tables in quotes, lists and code fences are read as the renderer reads them
- The split of a text into plain parts and formulas of math.ts, so a cell's formulas follow the renderer's closing-dollar rule

Provides:
- The tables of a source with each row's position and the text of its cells
- New sources with a cell changed, a row or column added, or an empty row or column removed
- Conversion between a cell's source and its editable text, with plain pipes and real line breaks

Invariants:
- A cell's source never holds a bare pipe or a line break
- The header row and the last column are never removed

Facts:
- The math plugin keeps an escaped pipe inside `$…$` as LaTeX, so pipes typed in a formula become `\vert`, while pipes in text become `\|`
- A `$$…$$` formula in a cell holds no single `$`, unlike one in raw HTML
- A source that also holds raw HTML tables yields no tables, since rendered tables could not be told apart
- Edited rows are rewritten in one plain format, so manual column alignment in those lines is lost
- Rows shorter than the header are filled up when edited, as the renderer shows them

## Directory

- [`src/frontend/components/content/markdown/`](../markdown.md)

## Imports

- [`src/frontend/components/content/markdown/math.ts`](math.ts.md)

## Imported by

- [`src/frontend/components/content/markdown/MarkdownRenderer.tsx`](MarkdownRenderer.tsx.md)
- [`src/frontend/components/content/markdown/TableCellEditor.tsx`](TableCellEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`sourceTables`](#interface-sourceTables) | function | ×2 | ×5 | The pipe tables of `source` in document order. Empty when it also holds raw HTML tables: rendered tables could then not… | `src/frontend/components/content/markdown/markdownTables.ts:43-66` |
| [`CellPosition`](#interface-CellPosition) | interface | ×1 | ×3 |  | `src/frontend/components/content/markdown/markdownTables.ts:23` |
| [`cellToText`](#interface-cellToText) | function | ×1 | ×1 | A cell's source as it is edited: plain pipes, real line breaks. | `src/frontend/components/content/markdown/markdownTables.ts:69-72` |
| [`withCell`](#interface-withCell) | function | ×1 | ×1 |  | `src/frontend/components/content/markdown/markdownTables.ts:106-113` |
| [`withColumnAdded`](#interface-withColumnAdded) | function | ×1 | ×1 |  | `src/frontend/components/content/markdown/markdownTables.ts:129-131` |
| [`withRowAdded`](#interface-withRowAdded) | function | ×1 | ×1 |  | `src/frontend/components/content/markdown/markdownTables.ts:115-119` |
| [`withoutEmptyLine`](#interface-withoutEmptyLine) | function | ×1 | ×1 | Without the row at `position` if it is empty, else without its column if that is empty, else null. The header row and… | `src/frontend/components/content/markdown/markdownTables.ts:134-143` |
| [`SourceTable`](#interface-SourceTable) | interface | ×0 | ×0 |  | `src/frontend/components/content/markdown/markdownTables.ts:17-21` |
| [`textToCell`](#interface-textToCell) | function | ×0 | ×0 | Edited text as a cell's source, which holds no bare pipe and no line break. | `src/frontend/components/content/markdown/markdownTables.ts:75-84` |

<a id="interface-sourceTables"></a>

**`sourceTables`** · `src/frontend/components/content/markdown/markdownTables.ts:43-66` · function · ×2 files · ×5 uses

```ts
export function sourceTables(source: string): SourceTable[]
```

The pipe tables of `source` in document order. Empty when it also holds raw HTML tables: rendered tables could then not be told apart.

<a id="interface-CellPosition"></a>

**`CellPosition`** · `src/frontend/components/content/markdown/markdownTables.ts:23` · interface · ×1 files · ×3 uses

```ts
export interface CellPosition
```

<a id="interface-cellToText"></a>

**`cellToText`** · `src/frontend/components/content/markdown/markdownTables.ts:69-72` · function · ×1 files · ×1 uses

```ts
export function cellToText(cell: string): string
```

A cell's source as it is edited: plain pipes, real line breaks.

<a id="interface-withCell"></a>

**`withCell`** · `src/frontend/components/content/markdown/markdownTables.ts:106-113` · function · ×1 files · ×1 uses

```ts
export function withCell(source: string, table: SourceTable, { row, column }: CellPosition, text: string): string
```

<a id="interface-withColumnAdded"></a>

**`withColumnAdded`** · `src/frontend/components/content/markdown/markdownTables.ts:129-131` · function · ×1 files · ×1 uses

```ts
export function withColumnAdded(source: string, table: SourceTable): string
```

<a id="interface-withRowAdded"></a>

**`withRowAdded`** · `src/frontend/components/content/markdown/markdownTables.ts:115-119` · function · ×1 files · ×1 uses

```ts
export function withRowAdded(source: string, table: SourceTable): string
```

<a id="interface-withoutEmptyLine"></a>

**`withoutEmptyLine`** · `src/frontend/components/content/markdown/markdownTables.ts:134-143` · function · ×1 files · ×1 uses

```ts
export function withoutEmptyLine(source: string, table: SourceTable, { row, column }: CellPosition): string | null
```

Without the row at `position` if it is empty, else without its column if that is empty, else null. The header row and the last column stay.

<a id="interface-SourceTable"></a>

**`SourceTable`** · `src/frontend/components/content/markdown/markdownTables.ts:17-21` · interface · ×0 files · ×0 uses

```ts
export interface SourceTable
```

<a id="interface-textToCell"></a>

**`textToCell`** · `src/frontend/components/content/markdown/markdownTables.ts:75-84` · function · ×0 files · ×0 uses

```ts
export function textToCell(text: string): string
```

Edited text as a cell's source, which holds no bare pipe and no line break.
