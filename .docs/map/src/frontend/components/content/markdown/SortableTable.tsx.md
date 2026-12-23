# `src/frontend/components/content/markdown/SortableTable.tsx`

Read-only table whose headers sort the shown rows: ascending, descending, as written. The markdown itself never changes.

## Directory

- [`src/frontend/components/content/markdown/`](../markdown.md)

## Imported by

- [`src/frontend/components/content/markdown/components.tsx`](components.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SORTABLE_TABLE_COMPONENTS`](#interface-SORTABLE_TABLE_COMPONENTS) | constant | ×1 | ×1 |  | `src/frontend/components/content/markdown/SortableTable.tsx:90` |
| [`compareCells`](#interface-compareCells) | function | ×0 | ×0 | Numbers by value (`1,200 ms`, `45%`), other text by language, empty cells last in both directions. | `src/frontend/components/content/markdown/SortableTable.tsx:31-36` |

<a id="interface-SORTABLE_TABLE_COMPONENTS"></a>

**`SORTABLE_TABLE_COMPONENTS`** · `src/frontend/components/content/markdown/SortableTable.tsx:90` · constant · ×1 files · ×1 uses

```tsx
export const SORTABLE_TABLE_COMPONENTS: Components
```

<a id="interface-compareCells"></a>

**`compareCells`** · `src/frontend/components/content/markdown/SortableTable.tsx:31-36` · function · ×0 files · ×0 uses

```tsx
export function compareCells(a: string, b: string, descending: boolean): number
```

Numbers by value (`1,200 ms`, `45%`), other text by language, empty cells last in both directions.
