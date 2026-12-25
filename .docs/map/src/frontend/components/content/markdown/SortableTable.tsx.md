# `src/frontend/components/content/markdown/SortableTable.tsx`

Read-only markdown tables whose rows the reader can sort by clicking a column header.

Consumes:
- The syntax node Streamdown passes to each element, from which cell texts are read

Provides:
- Sorting per column that cycles through ascending, descending and the written order
- Cell comparison that orders numbers by signed value, other text by language, and keeps empty cells last

Invariants:
- Header cells are matched to columns by node identity, so table and header must get nodes of the same tree

State:
- The chosen sort lives in each table and is never written to the markdown

Facts:
- Tables with fewer than three body rows are not sortable
- The written order is kept when the rendered rows and the syntax rows differ in number
- A header click does nothing while text is selected, so headers stay copyable
- Leading symbols before a number are skipped; a minus counts before or after the currency, as hyphen, non-breaking hyphen, en dash or minus sign
- Currencies written in letters are recognised only from a short fixed list, so that labels such as `A-10` are not read as negative numbers
- Accounting notation is not negative: `(5)` sorts as 5

## Directory

- [`src/frontend/components/content/markdown/`](../markdown.md)

## Imports

- [`src/frontend/components/content/markdown/hast.ts`](hast.ts.md)

## Imported by

- [`src/frontend/components/content/markdown/components.tsx`](components.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SORTABLE_TABLE_COMPONENTS`](#interface-SORTABLE_TABLE_COMPONENTS) | constant | ×1 | ×1 |  | `src/frontend/components/content/markdown/SortableTable.tsx:91` |
| [`compareCells`](#interface-compareCells) | function | ×0 | ×0 | Numbers by value (`1,200 ms`, `45%`, `-$5`), other text by language, empty cells last in both directions. | `src/frontend/components/content/markdown/SortableTable.tsx:32-37` |

<a id="interface-SORTABLE_TABLE_COMPONENTS"></a>

**`SORTABLE_TABLE_COMPONENTS`** · `src/frontend/components/content/markdown/SortableTable.tsx:91` · constant · ×1 files · ×1 uses

```tsx
export const SORTABLE_TABLE_COMPONENTS: Components
```

<a id="interface-compareCells"></a>

**`compareCells`** · `src/frontend/components/content/markdown/SortableTable.tsx:32-37` · function · ×0 files · ×0 uses

```tsx
export function compareCells(a: string, b: string, descending: boolean): number
```

Numbers by value (`1,200 ms`, `45%`, `-$5`), other text by language, empty cells last in both directions.
