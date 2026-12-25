# `src/frontend/features/pi/InsightCharts.tsx`

Small hand-drawn chart kit for the factory's Analytics tab: bars, box plots, stacked bars and trends

The analytics views map the factory's figures onto generic rows and points and hand them here to draw. Keeping the charts ignorant of the factory's data lets the views that draw with them share one look; the swimlanes and the waiting shares draw their own bars.

Consumes:
- Plain rows, segments and points with a caller-supplied value formatter

Provides:
- Bar, distribution, stacked and trend charts in ink tones
- The shared wording and formatting for unknown figures, shares and partial per-role records

Invariants:
- A null value never draws as a zero bar or a zero point: it reads "unknown", or "not recorded" in the stacked chart and newer views
- A null trend point keeps its slot on the axis and breaks the line
- All box plots of one chart share a single axis that also covers the outliers

State:
- Whether a distribution chart shows bars or box plots, per chart

Facts:
- Bar lengths are relative to the largest value within the same chart, so bars of two charts are not comparable
- In box mode the figure beside a row is the median, not the row's value
- Segment tones follow the order of first appearance and repeat after twelve keys
- An outlier is a button only when its point has a select handler

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/InsightBlockers.tsx`](InsightBlockers.tsx.md)
- [`src/frontend/features/pi/InsightContext.tsx`](InsightContext.tsx.md)
- [`src/frontend/features/pi/InsightRuntime.tsx`](InsightRuntime.tsx.md)
- [`src/frontend/features/pi/InsightSpecifications.tsx`](InsightSpecifications.tsx.md)
- [`src/frontend/features/pi/InsightSummary.tsx`](InsightSummary.tsx.md)
- [`src/frontend/features/pi/InsightSwimlanes.tsx`](InsightSwimlanes.tsx.md)
- [`src/frontend/features/pi/WaveAnalytics.tsx`](WaveAnalytics.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NOT_RECORDED`](#interface-NOT_RECORDED) | constant | ×5 | ×8 | The word every new view shows for a null figure. | `src/frontend/features/pi/InsightCharts.tsx:26` |
| [`formatShare`](#interface-formatShare) | constant | ×4 | ×8 | 0..1 as a whole percent, e.g. 0.42 -> "42%". | `src/frontend/features/pi/InsightCharts.tsx:42` |
| [`presentEntries`](#interface-presentEntries) | function | ×4 | ×8 | The present entries of a partial record (the answer's per-role figures), in the answer's key order. | `src/frontend/features/pi/InsightCharts.tsx:37-39` |
| [`StackedBarChart`](#interface-StackedBarChart) | function | ×3 | ×5 | Horizontal stacked bars; a row's length is its segments' sum relative to the largest row sum. A legend names the… | `src/frontend/features/pi/InsightCharts.tsx:129-173` |
| [`StackedRow`](#interface-StackedRow) | interface | ×3 | ×5 | segments null: not recorded, drawn as no bar. figure: the text right of the bar (e.g. a cache share); a null-segments… | `src/frontend/features/pi/InsightCharts.tsx:23` |
| [`formatRecorded`](#interface-formatRecorded) | function | ×3 | ×8 | `format(value)`, or NOT_RECORDED for null. | `src/frontend/features/pi/InsightCharts.tsx:29-31` |
| [`DistributionChart`](#interface-DistributionChart) | function | ×2 | ×6 | Bars by default; one toggle in its title row switches this chart alone to horizontal box plots on one axis shared by… | `src/frontend/features/pi/InsightCharts.tsx:66-83` |
| [`labelOf`](#interface-labelOf) | constant | ×2 | ×3 | The label for `key`; a key without one keeps its raw name. | `src/frontend/features/pi/InsightCharts.tsx:34` |
| [`ChartPoint`](#interface-ChartPoint) | interface | ×1 | ×1 | A marked point (an outlier of the answer, above its role's threshold); `onSelect` opens its agent window. | `src/frontend/features/pi/InsightCharts.tsx:14` |
| [`ChartRow`](#interface-ChartRow) | interface | ×1 | ×4 | One row of a horizontal chart. value null: unknown, shown as the word "unknown", never as a 0 bar. | `src/frontend/features/pi/InsightCharts.tsx:16` |
| [`StackedSegment`](#interface-StackedSegment) | interface | ×1 | ×1 |  | `src/frontend/features/pi/InsightCharts.tsx:21` |
| [`TrendChart`](#interface-TrendChart) | function | ×1 | ×3 | A small chart of one value per point in time, oldest first; a null value is a gap, never 0. | `src/frontend/features/pi/InsightCharts.tsx:86-125` |
| [`BarChart`](#interface-BarChart) | function | ×0 | ×0 | Horizontal bars, lengths relative to the largest known value of its rows. | `src/frontend/features/pi/InsightCharts.tsx:56-62` |
| [`BoxSummary`](#interface-BoxSummary) | interface | ×0 | ×0 | What a box plot draws; the factory's `FiveNumbers` is assignable to it. | `src/frontend/features/pi/InsightCharts.tsx:12` |

<a id="interface-NOT_RECORDED"></a>

**`NOT_RECORDED`** · `src/frontend/features/pi/InsightCharts.tsx:26` · constant · ×5 files · ×8 uses

```tsx
export const NOT_RECORDED
```

The word every new view shows for a null figure.

<a id="interface-formatShare"></a>

**`formatShare`** · `src/frontend/features/pi/InsightCharts.tsx:42` · constant · ×4 files · ×8 uses

```tsx
export const formatShare
```

0..1 as a whole percent, e.g. 0.42 -> "42%".

<a id="interface-presentEntries"></a>

**`presentEntries`** · `src/frontend/features/pi/InsightCharts.tsx:37-39` · function · ×4 files · ×8 uses

```tsx
export function presentEntries<K extends string, V>(record: Partial<Record<K, V>>): [K, V][]
```

The present entries of a partial record (the answer's per-role figures), in the answer's key order.

<a id="interface-StackedBarChart"></a>

**`StackedBarChart`** · `src/frontend/features/pi/InsightCharts.tsx:129-173` · function · ×3 files · ×5 uses

```tsx
export function StackedBarChart({ title, rows, formatValue, note }: {
  title: string
  rows: StackedRow[]
  formatValue: (value: number) => string
  note?: string
}): ReactNode
```

Horizontal stacked bars; a row's length is its segments' sum relative to the largest row sum.
 A legend names the segments, hover on a segment shows its label and formatted value.

<a id="interface-StackedRow"></a>

**`StackedRow`** · `src/frontend/features/pi/InsightCharts.tsx:23` · interface · ×3 files · ×5 uses

```tsx
export interface StackedRow
```

segments null: not recorded, drawn as no bar. figure: the text right of the bar (e.g. a cache share); a null-segments row without one shows NOT_RECORDED.

<a id="interface-formatRecorded"></a>

**`formatRecorded`** · `src/frontend/features/pi/InsightCharts.tsx:29-31` · function · ×3 files · ×8 uses

```tsx
export function formatRecorded(value: number | null, format: (value: number) => string): string
```

`format(value)`, or NOT_RECORDED for null.

<a id="interface-DistributionChart"></a>

**`DistributionChart`** · `src/frontend/features/pi/InsightCharts.tsx:66-83` · function · ×2 files · ×6 uses

```tsx
export function DistributionChart({ title, rows, formatValue }: ChartProps): ReactNode
```

Bars by default; one toggle in its title row switches this chart alone to horizontal box plots on one axis shared by its rows,
 whiskers at min/max, outliers as points on them. A row whose distribution is null or absent shows "unknown" in box mode.

<a id="interface-labelOf"></a>

**`labelOf`** · `src/frontend/features/pi/InsightCharts.tsx:34` · constant · ×2 files · ×3 uses

```tsx
export const labelOf
```

The label for `key`; a key without one keeps its raw name.

<a id="interface-ChartPoint"></a>

**`ChartPoint`** · `src/frontend/features/pi/InsightCharts.tsx:14` · interface · ×1 files · ×1 uses

```tsx
export interface ChartPoint
```

A marked point (an outlier of the answer, above its role's threshold); `onSelect` opens its agent window.

<a id="interface-ChartRow"></a>

**`ChartRow`** · `src/frontend/features/pi/InsightCharts.tsx:16` · interface · ×1 files · ×4 uses

```tsx
export interface ChartRow
```

One row of a horizontal chart. value null: unknown, shown as the word "unknown", never as a 0 bar.

<a id="interface-StackedSegment"></a>

**`StackedSegment`** · `src/frontend/features/pi/InsightCharts.tsx:21` · interface · ×1 files · ×1 uses

```tsx
export interface StackedSegment
```

<a id="interface-TrendChart"></a>

**`TrendChart`** · `src/frontend/features/pi/InsightCharts.tsx:86-125` · function · ×1 files · ×3 uses

```tsx
export function TrendChart({ title, points, formatValue }: { title: string; points: TrendPoint[]; formatValue: (value: number) => string }): ReactNode
```

A small chart of one value per point in time, oldest first; a null value is a gap, never 0.

<a id="interface-BarChart"></a>

**`BarChart`** · `src/frontend/features/pi/InsightCharts.tsx:56-62` · function · ×0 files · ×0 uses

```tsx
export function BarChart({ title, rows, formatValue }: ChartProps): ReactNode
```

Horizontal bars, lengths relative to the largest known value of its rows.

<a id="interface-BoxSummary"></a>

**`BoxSummary`** · `src/frontend/features/pi/InsightCharts.tsx:12` · interface · ×0 files · ×0 uses

```tsx
export interface BoxSummary
```

What a box plot draws; the factory's `FiveNumbers` is assignable to it.
