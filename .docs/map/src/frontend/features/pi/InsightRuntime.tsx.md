# `src/frontend/features/pi/InsightRuntime.tsx`

The Analytics tab's runtime views (contract insights-metrics-ui): where a scope's wall time went, and how parallel it…

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/pi/InsightCharts.tsx`](InsightCharts.tsx.md)
- [`src/frontend/features/pi/subagents.ts`](subagents.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../lib/factory-answers/answers.ts.md)

## Imported by

- [`src/frontend/features/pi/WaveAnalytics.tsx`](WaveAnalytics.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`RuntimeViews`](#interface-RuntimeViews) | function | ×1 | ×1 | Runtime breakdown with its gates, then effective parallelism. | `src/frontend/features/pi/InsightRuntime.tsx:40-53` |

<a id="interface-RuntimeViews"></a>

**`RuntimeViews`** · `src/frontend/features/pi/InsightRuntime.tsx:40-53` · function · ×1 files · ×1 uses

```tsx
export function RuntimeViews({ runtime, parallelism, isAllWaves }: {
  runtime: RuntimeBreakdown | null
  parallelism: ParallelismInsight
  isAllWaves: boolean
}): ReactNode
```

Runtime breakdown with its gates, then effective parallelism.
