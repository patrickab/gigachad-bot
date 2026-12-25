# `src/frontend/features/factory-panel/InsightSummary.tsx`

The top of the Factory sidebar's Analytics tab: the answer's `summary` of the recent waves against those before.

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
| [`OpenWave`](#interface-OpenWave) | type | ×1 | ×2 |  | `src/frontend/features/factory-panel/InsightSummary.tsx:10` |
| [`SummaryViews`](#interface-SummaryViews) | function | ×1 | ×1 |  | `src/frontend/features/factory-panel/InsightSummary.tsx:21-59` |

<a id="interface-OpenWave"></a>

**`OpenWave`** · `src/frontend/features/factory-panel/InsightSummary.tsx:10` · type · ×1 files · ×2 uses

```tsx
export type OpenWave
```

<a id="interface-SummaryViews"></a>

**`SummaryViews`** · `src/frontend/features/factory-panel/InsightSummary.tsx:21-59` · function · ×1 files · ×1 uses

```tsx
export function SummaryViews({ summary, at, onOpenWave }: { summary: InsightSummary; at: string; onOpenWave: OpenWave }): ReactNode
```
