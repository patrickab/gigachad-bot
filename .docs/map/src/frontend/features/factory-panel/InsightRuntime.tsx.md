# `src/frontend/features/factory-panel/InsightRuntime.tsx`

The Analytics tab's runtime views (contract insights-metrics-ui): where a scope's wall time went, and how parallel it…

## Directory

- [`src/frontend/features/factory-panel/`](../factory-panel.md)

## Imports

- [`src/frontend/features/factory-panel/InsightCharts.tsx`](InsightCharts.tsx.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../lib/factory-answers/answers.ts.md)

## Imported by

- [`src/frontend/features/factory-panel/WaveAnalytics.tsx`](WaveAnalytics.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`RuntimeViews`](#interface-RuntimeViews) | function | ×1 | ×1 | Runtime breakdown with its gates, then effective parallelism. | `src/frontend/features/factory-panel/InsightRuntime.tsx:41-54` |

<a id="interface-RuntimeViews"></a>

**`RuntimeViews`** · `src/frontend/features/factory-panel/InsightRuntime.tsx:41-54` · function · ×1 files · ×1 uses

```tsx
export function RuntimeViews({ runtime, parallelism, isAllWaves }: {
  runtime: RuntimeBreakdown | null
  parallelism: ParallelismInsight
  isAllWaves: boolean
}): ReactNode
```

Runtime breakdown with its gates, then effective parallelism.
