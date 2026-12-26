# `src/frontend/features/factory-panel/sortedByValue.ts`

Stable sort of table rows by one sortable value; shared by the Factory sidebar's tables.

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
