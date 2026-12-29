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
- [`src/frontend/features/factory/panel/InsightSwimlanes.tsx`](InsightSwimlanes.tsx.md)
- [`src/frontend/features/factory/panel/WaveAnalytics.tsx`](WaveAnalytics.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NOTE`](#interface-NOTE) | constant | ×6 | ×9 |  | `src/frontend/features/factory/panel/InsightCharts.tsx:22` |
| [`presentEntries`](#interface-presentEntries) | function | ×5 | ×9 |  | `src/frontend/features/factory/panel/InsightCharts.tsx:31-33` |
| [`NOT_RECORDED`](#interface-NOT_RECORDED) | constant | ×4 | ×5 |  | `src/frontend/features/factory/panel/InsightCharts.tsx:21` |
| [`StackedBarChart`](#interface-StackedBarChart) | function | ×4 | ×6 | A row's length is its segments' sum relative to the largest row sum. | `src/frontend/features/factory/panel/InsightCharts.tsx:105-150` |
| [`StackedRow`](#interface-StackedRow) | interface | ×4 | ×6 | `figure` is the text right of the bar. | `src/frontend/features/factory/panel/InsightCharts.tsx:18` |
| [`formatRecorded`](#interface-formatRecorded) | function | ×4 | ×9 |  | `src/frontend/features/factory/panel/InsightCharts.tsx:24-26` |
| [`formatShare`](#interface-formatShare) | constant | ×4 | ×8 |  | `src/frontend/features/factory/panel/InsightCharts.tsx:35` |
| [`labelOf`](#interface-labelOf) | constant | ×3 | ×4 | A key without a label keeps its raw name. | `src/frontend/features/factory/panel/InsightCharts.tsx:29` |
| [`CHART_LINE`](#interface-CHART_LINE) | constant | ×2 | ×3 |  | `src/frontend/features/factory/panel/InsightCharts.tsx:44` |
| [`ChartLineCells`](#interface-ChartLineCells) | function | ×2 | ×4 | Label, track and figure of one line; the element around them has the class `CHART_LINE`, `children` lie on the track. | `src/frontend/features/factory/panel/InsightCharts.tsx:189-199` |
| [`DistributionChart`](#interface-DistributionChart) | function | ×2 | ×6 | Bars, switchable to box plots on one shared axis: whiskers at min and max, outliers as points. | `src/frontend/features/factory/panel/InsightCharts.tsx:50-62` |
| [`Figure`](#interface-Figure) | function | ×2 | ×8 | A figure under its label. | `src/frontend/features/factory/panel/InsightCharts.tsx:178-186` |
| [`TextToggle`](#interface-TextToggle) | function | ×2 | ×4 | A button of plain small text that switches a view; the caller gives its `aria-pressed` or `aria-expanded`. | `src/frontend/features/factory/panel/InsightCharts.tsx:173-175` |
| [`UNKNOWN`](#interface-UNKNOWN) | constant | ×2 | ×2 |  | `src/frontend/features/factory/panel/InsightCharts.tsx:20` |
| [`ChartAxis`](#interface-ChartAxis) | function | ×1 | ×1 | The ticks below chart lines, spread evenly over the width of their tracks. | `src/frontend/features/factory/panel/InsightCharts.tsx:206-216` |
| [`ChartPoint`](#interface-ChartPoint) | interface | ×1 | ×1 |  | `src/frontend/features/factory/panel/InsightCharts.tsx:10` |
| [`ChartRow`](#interface-ChartRow) | interface | ×1 | ×4 |  | `src/frontend/features/factory/panel/InsightCharts.tsx:11` |
| [`StackedSegment`](#interface-StackedSegment) | interface | ×1 | ×1 |  | `src/frontend/features/factory/panel/InsightCharts.tsx:16` |
| [`TrendChart`](#interface-TrendChart) | function | ×1 | ×3 | `points` come oldest first; a null value is a gap. | `src/frontend/features/factory/panel/InsightCharts.tsx:65-102` |
| [`BoxSummary`](#interface-BoxSummary) | interface | ×0 | ×0 |  | `src/frontend/features/factory/panel/InsightCharts.tsx:9` |

<a id="interface-NOTE"></a>

**`NOTE`** · `src/frontend/features/factory/panel/InsightCharts.tsx:22` · constant · ×6 files · ×9 uses

```tsx
export const NOTE
```

<a id="interface-presentEntries"></a>

**`presentEntries`** · `src/frontend/features/factory/panel/InsightCharts.tsx:31-33` · function · ×5 files · ×9 uses

```tsx
export function presentEntries<K extends string, V>(record: Partial<Record<K, V>>): [K, V][]
```

<a id="interface-NOT_RECORDED"></a>

**`NOT_RECORDED`** · `src/frontend/features/factory/panel/InsightCharts.tsx:21` · constant · ×4 files · ×5 uses

```tsx
export const NOT_RECORDED
```

<a id="interface-StackedBarChart"></a>

**`StackedBarChart`** · `src/frontend/features/factory/panel/InsightCharts.tsx:105-150` · function · ×4 files · ×6 uses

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

**`StackedRow`** · `src/frontend/features/factory/panel/InsightCharts.tsx:18` · interface · ×4 files · ×6 uses

```tsx
export interface StackedRow
```

`figure` is the text right of the bar.

<a id="interface-formatRecorded"></a>

**`formatRecorded`** · `src/frontend/features/factory/panel/InsightCharts.tsx:24-26` · function · ×4 files · ×9 uses

```tsx
export function formatRecorded(value: number | null, format: (value: number) => string): string
```

<a id="interface-formatShare"></a>

**`formatShare`** · `src/frontend/features/factory/panel/InsightCharts.tsx:35` · constant · ×4 files · ×8 uses

```tsx
export const formatShare
```

<a id="interface-labelOf"></a>

**`labelOf`** · `src/frontend/features/factory/panel/InsightCharts.tsx:29` · constant · ×3 files · ×4 uses

```tsx
export const labelOf
```

A key without a label keeps its raw name.

<a id="interface-CHART_LINE"></a>

**`CHART_LINE`** · `src/frontend/features/factory/panel/InsightCharts.tsx:44` · constant · ×2 files · ×3 uses

```tsx
export const CHART_LINE
```

<a id="interface-ChartLineCells"></a>

**`ChartLineCells`** · `src/frontend/features/factory/panel/InsightCharts.tsx:189-199` · function · ×2 files · ×4 uses

```tsx
export function ChartLineCells({ label, figure, children }: { label: string; figure: string; children: ReactNode }): ReactNode
```

Label, track and figure of one line; the element around them has the class `CHART_LINE`, `children` lie on the track.

<a id="interface-DistributionChart"></a>

**`DistributionChart`** · `src/frontend/features/factory/panel/InsightCharts.tsx:50-62` · function · ×2 files · ×6 uses

```tsx
export function DistributionChart({ title, rows, formatValue }: ChartProps): ReactNode
```

Bars, switchable to box plots on one shared axis: whiskers at min and max, outliers as points.

<a id="interface-Figure"></a>

**`Figure`** · `src/frontend/features/factory/panel/InsightCharts.tsx:178-186` · function · ×2 files · ×8 uses

```tsx
export function Figure({ label, value, isLarge = false }: { label: string; value: string; isLarge?: boolean }): ReactNode
```

A figure under its label.

<a id="interface-TextToggle"></a>

**`TextToggle`** · `src/frontend/features/factory/panel/InsightCharts.tsx:173-175` · function · ×2 files · ×4 uses

```tsx
export function TextToggle({ className, ...props }: Omit<ComponentProps<"button">, "type">): ReactNode
```

A button of plain small text that switches a view; the caller gives its `aria-pressed` or `aria-expanded`.

<a id="interface-UNKNOWN"></a>

**`UNKNOWN`** · `src/frontend/features/factory/panel/InsightCharts.tsx:20` · constant · ×2 files · ×2 uses

```tsx
export const UNKNOWN
```

<a id="interface-ChartAxis"></a>

**`ChartAxis`** · `src/frontend/features/factory/panel/InsightCharts.tsx:206-216` · function · ×1 files · ×1 uses

```tsx
export function ChartAxis({ ticks }: { ticks: string[] }): ReactNode
```

The ticks below chart lines, spread evenly over the width of their tracks.

<a id="interface-ChartPoint"></a>

**`ChartPoint`** · `src/frontend/features/factory/panel/InsightCharts.tsx:10` · interface · ×1 files · ×1 uses

```tsx
export interface ChartPoint
```

<a id="interface-ChartRow"></a>

**`ChartRow`** · `src/frontend/features/factory/panel/InsightCharts.tsx:11` · interface · ×1 files · ×4 uses

```tsx
export interface ChartRow
```

<a id="interface-StackedSegment"></a>

**`StackedSegment`** · `src/frontend/features/factory/panel/InsightCharts.tsx:16` · interface · ×1 files · ×1 uses

```tsx
export interface StackedSegment
```

<a id="interface-TrendChart"></a>

**`TrendChart`** · `src/frontend/features/factory/panel/InsightCharts.tsx:65-102` · function · ×1 files · ×3 uses

```tsx
export function TrendChart({ title, points, formatValue }: { title: string; points: TrendPoint[]; formatValue: (value: number) => string }): ReactNode
```

`points` come oldest first; a null value is a gap.

<a id="interface-BoxSummary"></a>

**`BoxSummary`** · `src/frontend/features/factory/panel/InsightCharts.tsx:9` · interface · ×0 files · ×0 uses

```tsx
export interface BoxSummary
```
