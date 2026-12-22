# `src/frontend/features/pi/sortedByValue.ts`

Stable sort of rows by one sortable value with nulls last, shared by the factory sidebar's tables.

Imports its SortDirection type from agentsTable.ts, the otherwise-dead model of the old agents table.

Consumes:
- SortDirection from ./agentsTable

Provides:
- sortedByValue

Invariants:
- Null values sort last in both directions

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/pi/agentsTable.ts`](agentsTable.ts.md)

## Imported by

- [`src/frontend/features/pi/InsightSpecifications.tsx`](InsightSpecifications.tsx.md)
- [`src/frontend/features/pi/agentsTable.ts`](agentsTable.ts.md)
- [`src/frontend/features/pi/waveAnalytics.ts`](waveAnalytics.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`sortedByValue`](#interface-sortedByValue) | function | ×3 | ×3 | Stable; null values last in both directions. | `src/frontend/features/pi/sortedByValue.ts:7-16` |

<a id="interface-sortedByValue"></a>

**`sortedByValue`** · `src/frontend/features/pi/sortedByValue.ts:7-16` · function · ×3 files · ×3 uses

```ts
export function sortedByValue<Row>(rows: readonly Row[], sortValue: (row: Row) => string | number | null, direction: SortDirection): Row[]
```

Stable; null values last in both directions.
