# `src/frontend/features/factory/panel/InsightStandstills.tsx`

Analytics section on how long waves stood still while nobody was asked, by week, plan and cause

Consumes:
- The standstill figures and the counts of covered and uncovered waves from the factory's analytics answer

Provides:
- A stacked chart of standstill time per week and a table per week, plan and cause, newest week first

Invariants:
- Without a covered wave it reads "not recorded", never 0; uncovered waves are named

Facts:
- A new standstill cause of the factory needs a label here

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/features/factory/panel/InsightCharts.tsx`](InsightCharts.tsx.md)
- [`src/frontend/features/factory/panel/sortableTable.tsx`](sortableTable.tsx.md)
- [`src/frontend/lib/domain/factory.ts`](../../../lib/domain/factory.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../../lib/factory-answers/answers.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/WaveAnalytics.tsx`](WaveAnalytics.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`StandstillViews`](#interface-StandstillViews) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/InsightStandstills.tsx:32-58` |

<a id="interface-StandstillViews"></a>

**`StandstillViews`** · `src/frontend/features/factory/panel/InsightStandstills.tsx:32-58` · function · ×1 files · ×1 uses

```tsx
export function StandstillViews({ standstills }: { standstills: StandstillInsight }): ReactNode
```
