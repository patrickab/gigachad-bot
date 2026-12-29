# `src/frontend/features/factory/panel/sortableTable.tsx`

Shared cell styles, sortable column headers and row sorting for the factory's analytics tables

Consumes:
- Columns with a key and label, and a value per row and column

Provides:
- A table head where presses cycle ascending, descending and the answer's own order
- Stable sorting with empty values last in both directions

State:
- The chosen sort is held by the calling table

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imported by

- [`src/frontend/features/factory/panel/InsightBlockers.tsx`](InsightBlockers.tsx.md)
- [`src/frontend/features/factory/panel/InsightRuntime.tsx`](InsightRuntime.tsx.md)
- [`src/frontend/features/factory/panel/InsightSpecifications.tsx`](InsightSpecifications.tsx.md)
- [`src/frontend/features/factory/panel/InsightStandstills.tsx`](InsightStandstills.tsx.md)
- [`src/frontend/features/factory/panel/WaveAnalytics.tsx`](WaveAnalytics.tsx.md)
- [`src/frontend/features/factory/panel/waveAnalytics.ts`](waveAnalytics.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FIGURE_CELL`](#interface-FIGURE_CELL) | constant | ×5 | ×18 |  | `src/frontend/features/factory/panel/sortableTable.tsx:12` |
| [`CELL`](#interface-CELL) | constant | ×4 | ×19 |  | `src/frontend/features/factory/panel/sortableTable.tsx:11` |
| [`Sort`](#interface-Sort) | type | ×3 | ×3 |  | `src/frontend/features/factory/panel/sortableTable.tsx:8` |
| [`SortValue`](#interface-SortValue) | type | ×2 | ×2 |  | `src/frontend/features/factory/panel/sortableTable.tsx:9` |
| [`SortableHead`](#interface-SortableHead) | function | ×2 | ×2 |  | `src/frontend/features/factory/panel/sortableTable.tsx:24-50` |
| [`sortedRows`](#interface-sortedRows) | function | ×2 | ×2 | Stable; null values last in both directions. | `src/frontend/features/factory/panel/sortableTable.tsx:53-69` |

<a id="interface-FIGURE_CELL"></a>

**`FIGURE_CELL`** · `src/frontend/features/factory/panel/sortableTable.tsx:12` · constant · ×5 files · ×18 uses

```tsx
export const FIGURE_CELL
```

<a id="interface-CELL"></a>

**`CELL`** · `src/frontend/features/factory/panel/sortableTable.tsx:11` · constant · ×4 files · ×19 uses

```tsx
export const CELL
```

<a id="interface-Sort"></a>

**`Sort`** · `src/frontend/features/factory/panel/sortableTable.tsx:8` · type · ×3 files · ×3 uses

```tsx
export type Sort
```

<a id="interface-SortValue"></a>

**`SortValue`** · `src/frontend/features/factory/panel/sortableTable.tsx:9` · type · ×2 files · ×2 uses

```tsx
export type SortValue
```

<a id="interface-SortableHead"></a>

**`SortableHead`** · `src/frontend/features/factory/panel/sortableTable.tsx:24-50` · function · ×2 files · ×2 uses

```tsx
export function SortableHead({ columns, sort, setSort }: {
  columns: readonly SortableColumn[]
  sort: Sort
  setSort: Dispatch<SetStateAction<Sort>>
}): ReactNode
```

<a id="interface-sortedRows"></a>

**`sortedRows`** · `src/frontend/features/factory/panel/sortableTable.tsx:53-69` · function · ×2 files · ×2 uses

```tsx
export function sortedRows<Row, Column extends SortableColumn>(
  rows: readonly Row[],
  columns: readonly Column[],
  sort: Sort,
  sortValue: (row: Row, column: Column) => SortValue,
): Row[]
```

Stable; null values last in both directions.
