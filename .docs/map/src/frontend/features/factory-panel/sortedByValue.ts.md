# `src/frontend/features/factory-panel/sortedByValue.ts`

Sorts table rows by one value, ascending or descending, for the Factory sidebar's tables.

Consumes:
- A function giving each row's sort value; null stands for unknown

Provides:
- A sorted copy: the given rows are not changed, equal rows keep their order

Invariants:
- Null values come last in both directions, so reversing the order never brings unknown values to the top

Facts:
- Strings are compared with `<`, by character code and not by locale

## Directory

- [`src/frontend/features/factory-panel/`](../factory-panel.md)

## Imported by

- [`src/frontend/features/factory-panel/InsightSpecifications.tsx`](InsightSpecifications.tsx.md)
- [`src/frontend/features/factory-panel/waveAnalytics.ts`](waveAnalytics.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`sortedByValue`](#interface-sortedByValue) | function | ×2 | ×2 | Stable; null values last in both directions. | `src/frontend/features/factory-panel/sortedByValue.ts:7-16` |
| [`SortDirection`](#interface-SortDirection) | type | ×1 | ×1 |  | `src/frontend/features/factory-panel/sortedByValue.ts:4` |

<a id="interface-sortedByValue"></a>

**`sortedByValue`** · `src/frontend/features/factory-panel/sortedByValue.ts:7-16` · function · ×2 files · ×2 uses

```ts
export function sortedByValue<Row>(rows: readonly Row[], sortValue: (row: Row) => string | number | null, direction: SortDirection): Row[]
```

Stable; null values last in both directions.

<a id="interface-SortDirection"></a>

**`SortDirection`** · `src/frontend/features/factory-panel/sortedByValue.ts:4` · type · ×1 files · ×1 uses

```ts
export type SortDirection
```
