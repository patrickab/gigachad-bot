# `src/frontend/components/content/markdown/markdownTables.ts`

Pipe tables of a markdown source, and edits of one cell, row or column written back into that source.

## Directory

- [`src/frontend/components/content/markdown/`](../markdown.md)

## Imported by

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../LaTeXMarkdown.tsx.md)
- [`src/frontend/components/content/markdown/TableCellEditor.tsx`](TableCellEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`sourceTables`](#interface-sourceTables) | function | ×2 | ×5 | The pipe tables of `source` in document order. Empty when it also holds raw HTML tables: rendered tables could then not… | `src/frontend/components/content/markdown/markdownTables.ts:42-65` |
| [`CellPosition`](#interface-CellPosition) | interface | ×1 | ×3 |  | `src/frontend/components/content/markdown/markdownTables.ts:22` |
| [`cellToText`](#interface-cellToText) | function | ×1 | ×1 | A cell's source as it is edited: plain pipes, real line breaks. | `src/frontend/components/content/markdown/markdownTables.ts:79-81` |
| [`withCell`](#interface-withCell) | function | ×1 | ×1 |  | `src/frontend/components/content/markdown/markdownTables.ts:114-121` |
| [`withColumnAdded`](#interface-withColumnAdded) | function | ×1 | ×1 |  | `src/frontend/components/content/markdown/markdownTables.ts:137-139` |
| [`withRowAdded`](#interface-withRowAdded) | function | ×1 | ×1 |  | `src/frontend/components/content/markdown/markdownTables.ts:123-127` |
| [`withoutEmptyLine`](#interface-withoutEmptyLine) | function | ×1 | ×1 | Without the row at `position` if it is empty, else without its column if that is empty, else null. The header row and… | `src/frontend/components/content/markdown/markdownTables.ts:142-151` |
| [`SourceTable`](#interface-SourceTable) | interface | ×0 | ×0 |  | `src/frontend/components/content/markdown/markdownTables.ts:16-20` |
| [`textToCell`](#interface-textToCell) | function | ×0 | ×0 | Edited text as a cell's source, which holds no bare pipe and no line break. | `src/frontend/components/content/markdown/markdownTables.ts:84-92` |

<a id="interface-sourceTables"></a>

**`sourceTables`** · `src/frontend/components/content/markdown/markdownTables.ts:42-65` · function · ×2 files · ×5 uses

```ts
export function sourceTables(source: string): SourceTable[]
```

The pipe tables of `source` in document order. Empty when it also holds raw HTML tables: rendered tables could then not be told apart.

<a id="interface-CellPosition"></a>

**`CellPosition`** · `src/frontend/components/content/markdown/markdownTables.ts:22` · interface · ×1 files · ×3 uses

```ts
export interface CellPosition
```

<a id="interface-cellToText"></a>

**`cellToText`** · `src/frontend/components/content/markdown/markdownTables.ts:79-81` · function · ×1 files · ×1 uses

```ts
export function cellToText(cell: string): string
```

A cell's source as it is edited: plain pipes, real line breaks.

<a id="interface-withCell"></a>

**`withCell`** · `src/frontend/components/content/markdown/markdownTables.ts:114-121` · function · ×1 files · ×1 uses

```ts
export function withCell(source: string, table: SourceTable, { row, column }: CellPosition, text: string): string
```

<a id="interface-withColumnAdded"></a>

**`withColumnAdded`** · `src/frontend/components/content/markdown/markdownTables.ts:137-139` · function · ×1 files · ×1 uses

```ts
export function withColumnAdded(source: string, table: SourceTable): string
```

<a id="interface-withRowAdded"></a>

**`withRowAdded`** · `src/frontend/components/content/markdown/markdownTables.ts:123-127` · function · ×1 files · ×1 uses

```ts
export function withRowAdded(source: string, table: SourceTable): string
```

<a id="interface-withoutEmptyLine"></a>

**`withoutEmptyLine`** · `src/frontend/components/content/markdown/markdownTables.ts:142-151` · function · ×1 files · ×1 uses

```ts
export function withoutEmptyLine(source: string, table: SourceTable, { row, column }: CellPosition): string | null
```

Without the row at `position` if it is empty, else without its column if that is empty, else null. The header row and the last column stay.

<a id="interface-SourceTable"></a>

**`SourceTable`** · `src/frontend/components/content/markdown/markdownTables.ts:16-20` · interface · ×0 files · ×0 uses

```ts
export interface SourceTable
```

<a id="interface-textToCell"></a>

**`textToCell`** · `src/frontend/components/content/markdown/markdownTables.ts:84-92` · function · ×0 files · ×0 uses

```ts
export function textToCell(text: string): string
```

Edited text as a cell's source, which holds no bare pipe and no line break.
