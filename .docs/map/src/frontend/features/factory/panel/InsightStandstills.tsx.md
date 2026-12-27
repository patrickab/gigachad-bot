# `src/frontend/features/factory/panel/InsightStandstills.tsx`

The analytics page's view of standstills: how often and how long waves stood still while nobody was asked (contract…

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/features/factory/panel/InsightCharts.tsx`](InsightCharts.tsx.md)
- [`src/frontend/lib/domain/factory.ts`](../../../lib/domain/factory.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../../lib/factory-answers/answers.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/WaveAnalytics.tsx`](WaveAnalytics.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`StandstillViews`](#interface-StandstillViews) | function | ×1 | ×1 | Standstills per week, then per plan and week with their causes. `standstills` undefined: the factory release predates… | `src/frontend/features/factory/panel/InsightStandstills.tsx:38-64` |

<a id="interface-StandstillViews"></a>

**`StandstillViews`** · `src/frontend/features/factory/panel/InsightStandstills.tsx:38-64` · function · ×1 files · ×1 uses

```tsx
export function StandstillViews({ standstills }: { standstills: StandstillInsight | undefined }): ReactNode
```

Standstills per week, then per plan and week with their causes. `standstills` undefined: the factory release predates them.
