# `src/frontend/features/factory-panel/InsightSpecifications.tsx`

Sortable Analytics table comparing each specification's size and inputs with what it cost and how long it took

Part of the factory's Analytics tab. A specification is a written work order the factory carries out; setting its inputs beside its outcome lets a person see what makes work expensive.

Consumes:
- The specifications part of the factory's insights answer, which is null when only one wave is in scope

Provides:
- The specifications table; nothing at all when there are none

Invariants:
- Every figure is the answer's: the table only formats and sorts
- A null reads "not recorded", never zero, and sorts last in both directions

State:
- The sorted column and direction, per mounted table

Facts:
- Clicking a header cycles ascending, descending, then back to the answer's order
- The answer has no title for a specification, so a row shows its id, with the plan on hover
- Rows are keyed by plan and id together
- The map column shows only up-to-date map files; the other states are in its tooltip

## Directory

- [`src/frontend/features/factory-panel/`](../factory-panel.md)

## Imports

- [`src/frontend/features/factory-panel/InsightCharts.tsx`](InsightCharts.tsx.md)
- [`src/frontend/features/factory-panel/sortedByValue.ts`](sortedByValue.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../lib/factory-answers/answers.ts.md)

## Imported by

- [`src/frontend/features/factory-panel/WaveAnalytics.tsx`](WaveAnalytics.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SpecificationsTable`](#interface-SpecificationsTable) | function | ×1 | ×1 |  | `src/frontend/features/factory-panel/InsightSpecifications.tsx:63-105` |

<a id="interface-SpecificationsTable"></a>

**`SpecificationsTable`** · `src/frontend/features/factory-panel/InsightSpecifications.tsx:63-105` · function · ×1 files · ×1 uses

```tsx
export function SpecificationsTable({ specifications }: { specifications: SpecificationOutcome[] | null }): ReactNode
```
