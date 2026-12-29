# `src/frontend/features/factory/panel/InsightSummary.tsx`

The top of the factory's analytics page: what got better or worse in the recent waves

Consumes:
- The summary of the factory's `insights` answer and the time it was taken

Provides:
- The findings by tone, a daily trend and the unusually expensive waves, each named wave openable through the caller

Facts:
- The findings' sentences and figures arrive ready in the answer; this view only groups and lays them out
- With too few merged tasks, or nothing standing out, it says which
- The daily trend shows only from two days on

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
| [`OpenWave`](#interface-OpenWave) | type | ×1 | ×2 |  | `src/frontend/features/factory/panel/InsightSummary.tsx:8` |
| [`SummaryViews`](#interface-SummaryViews) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/InsightSummary.tsx:19-57` |

<a id="interface-OpenWave"></a>

**`OpenWave`** · `src/frontend/features/factory/panel/InsightSummary.tsx:8` · type · ×1 files · ×2 uses

```tsx
export type OpenWave
```

<a id="interface-SummaryViews"></a>

**`SummaryViews`** · `src/frontend/features/factory/panel/InsightSummary.tsx:19-57` · function · ×1 files · ×1 uses

```tsx
export function SummaryViews({ summary, at, onOpenWave }: { summary: InsightSummary; at: string; onOpenWave: OpenWave }): ReactNode
```
