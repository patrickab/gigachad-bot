# `src/frontend/features/factory/panel/InsightCharts.tsx`

Charts and small shared parts of the factory's analytics page: bars, box plots, stacked bars and a trend

Consumes:
- Rows and points that the analytics views have already mapped from the factory's figures

Provides:
- Charts in which a null value reads as unknown or not recorded and is not drawn as 0
- The shared wording and formatting of missing values and shares for the analytics views
- The chart line, time or value axis, labelled figure, text toggle and note style the views build their own parts from

Invariants:
- The charts know nothing of the `insights` answer: the views map it onto rows and points

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/InsightBlockers.tsx`](InsightBlockers.tsx.md)
- [`src/frontend/features/factory/panel/InsightContext.tsx`](InsightContext.tsx.md)
- [`src/frontend/features/factory/panel/InsightHandOvers.tsx`](InsightHandOvers.tsx.md)
- [`src/frontend/features/factory/panel/InsightRuntime.tsx`](InsightRuntime.tsx.md)
- [`src/frontend/features/factory/panel/InsightSpecifications.tsx`](InsightSpecifications.tsx.md)
- [`src/frontend/features/factory/panel/InsightStandstills.tsx`](InsightStandstills.tsx.md)
- [`src/frontend/features/factory/panel/InsightSummary.tsx`](InsightSummary.tsx.md)
- [`src/frontend/features/factory/panel/WaveAnalytics.tsx`](WaveAnalytics.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NOT_RECORDED`](#interface-NOT_RECORDED) | constant | ×5 | ×8 |  | `src/frontend/features/factory/panel/InsightCharts.tsx:19` |
| [`presentEntries`](#interface-presentEntries) | function | ×5 | ×9 |  | `src/frontend/features/factory/panel/InsightCharts.tsx:28-30` |
| [`StackedBarChart`](#interface-StackedBarChart) | function | ×4 | ×6 | A row's length is its segments' sum relative to the largest row sum. | `src/frontend/features/factory/panel/InsightCharts.tsx:114-159` |
| [`StackedRow`](#interface-StackedRow) | interface | ×4 | ×6 | `figure` is the text right of the bar. | `src/frontend/features/factory/panel/InsightCharts.tsx:17` |
| [`formatShare`](#interface-formatShare) | constant | ×4 | ×8 |  | `src/frontend/features/factory/panel/InsightCharts.tsx:32` |
| [`formatRecorded`](#interface-formatRecorded) | function | ×3 | ×8 |  | `src/frontend/features/factory/panel/InsightCharts.tsx:21-23` |
| [`labelOf`](#interface-labelOf) | constant | ×3 | ×4 | A key without a label keeps its raw name. | `src/frontend/features/factory/panel/InsightCharts.tsx:26` |
| [`DistributionChart`](#interface-DistributionChart) | function | ×2 | ×6 | Bars, switchable to box plots on one shared axis: whiskers at min and max, outliers as points. | `src/frontend/features/factory/panel/InsightCharts.tsx:54-71` |
| [`ChartPoint`](#interface-ChartPoint) | interface | ×1 | ×1 |  | `src/frontend/features/factory/panel/InsightCharts.tsx:9` |
| [`ChartRow`](#interface-ChartRow) | interface | ×1 | ×4 |  | `src/frontend/features/factory/panel/InsightCharts.tsx:10` |
| [`StackedSegment`](#interface-StackedSegment) | interface | ×1 | ×1 |  | `src/frontend/features/factory/panel/InsightCharts.tsx:15` |
| [`TrendChart`](#interface-TrendChart) | function | ×1 | ×3 | `points` come oldest first; a null value is a gap. | `src/frontend/features/factory/panel/InsightCharts.tsx:74-111` |
| [`BarChart`](#interface-BarChart) | function | ×0 | ×0 |  | `src/frontend/features/factory/panel/InsightCharts.tsx:45-51` |
| [`BoxSummary`](#interface-BoxSummary) | interface | ×0 | ×0 |  | `src/frontend/features/factory/panel/InsightCharts.tsx:8` |

<a id="interface-NOT_RECORDED"></a>

**`NOT_RECORDED`** · `src/frontend/features/factory/panel/InsightCharts.tsx:19` · constant · ×5 files · ×8 uses

```tsx
export const NOT_RECORDED
```

<a id="interface-presentEntries"></a>

**`presentEntries`** · `src/frontend/features/factory/panel/InsightCharts.tsx:28-30` · function · ×5 files · ×9 uses

```tsx
export function presentEntries<K extends string, V>(record: Partial<Record<K, V>>): [K, V][]
```

<a id="interface-StackedBarChart"></a>

**`StackedBarChart`** · `src/frontend/features/factory/panel/InsightCharts.tsx:114-159` · function · ×4 files · ×6 uses

```tsx
export function StackedBarChart({ title, rows, formatValue, note }: {
  title: string
  rows: StackedRow[]
  formatValue: (value: number) => string
  note?: string
}): ReactNode
```

A row's length is its segments' sum relative to the largest row sum.

<a id="interface-StackedRow"></a>

**`StackedRow`** · `src/frontend/features/factory/panel/InsightCharts.tsx:17` · interface · ×4 files · ×6 uses

```tsx
export interface StackedRow
```

`figure` is the text right of the bar.

<a id="interface-formatShare"></a>

**`formatShare`** · `src/frontend/features/factory/panel/InsightCharts.tsx:32` · constant · ×4 files · ×8 uses

```tsx
export const formatShare
```

<a id="interface-formatRecorded"></a>

**`formatRecorded`** · `src/frontend/features/factory/panel/InsightCharts.tsx:21-23` · function · ×3 files · ×8 uses

```tsx
export function formatRecorded(value: number | null, format: (value: number) => string): string
```

<a id="interface-labelOf"></a>

**`labelOf`** · `src/frontend/features/factory/panel/InsightCharts.tsx:26` · constant · ×3 files · ×4 uses

```tsx
export const labelOf
```

A key without a label keeps its raw name.

<a id="interface-DistributionChart"></a>

**`DistributionChart`** · `src/frontend/features/factory/panel/InsightCharts.tsx:54-71` · function · ×2 files · ×6 uses

```tsx
export function DistributionChart({ title, rows, formatValue }: ChartProps): ReactNode
```

Bars, switchable to box plots on one shared axis: whiskers at min and max, outliers as points.

<a id="interface-ChartPoint"></a>

**`ChartPoint`** · `src/frontend/features/factory/panel/InsightCharts.tsx:9` · interface · ×1 files · ×1 uses

```tsx
export interface ChartPoint
```

<a id="interface-ChartRow"></a>

**`ChartRow`** · `src/frontend/features/factory/panel/InsightCharts.tsx:10` · interface · ×1 files · ×4 uses

```tsx
export interface ChartRow
```

<a id="interface-StackedSegment"></a>

**`StackedSegment`** · `src/frontend/features/factory/panel/InsightCharts.tsx:15` · interface · ×1 files · ×1 uses

```tsx
export interface StackedSegment
```

<a id="interface-TrendChart"></a>

**`TrendChart`** · `src/frontend/features/factory/panel/InsightCharts.tsx:74-111` · function · ×1 files · ×3 uses

```tsx
export function TrendChart({ title, points, formatValue }: { title: string; points: TrendPoint[]; formatValue: (value: number) => string }): ReactNode
```

`points` come oldest first; a null value is a gap.

<a id="interface-BarChart"></a>

**`BarChart`** · `src/frontend/features/factory/panel/InsightCharts.tsx:45-51` · function · ×0 files · ×0 uses

```tsx
export function BarChart({ title, rows, formatValue }: ChartProps): ReactNode
```

<a id="interface-BoxSummary"></a>

**`BoxSummary`** · `src/frontend/features/factory/panel/InsightCharts.tsx:8` · interface · ×0 files · ×0 uses

```tsx
export interface BoxSummary
```
