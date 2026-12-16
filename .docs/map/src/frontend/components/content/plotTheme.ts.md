# `src/frontend/components/content/plotTheme.ts`

?

## Directory

- [`src/frontend/components/content/`](../content.md)

## Imported by

- [`src/frontend/components/content/PlotElement.tsx`](PlotElement.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`chartHeightFor`](#interface-chartHeightFor) | function | ×1 | ×1 | Per-row height: 0.6 aspect ratio clamped to 300-560px | `src/frontend/components/content/plotTheme.ts:40-42` |
| [`readPlotTheme`](#interface-readPlotTheme) | function | ×1 | ×1 | The app theme from the document's CSS variables. | `src/frontend/components/content/plotTheme.ts:50-59` |
| [`subplotRowsFor`](#interface-subplotRowsFor) | function | ×1 | ×1 | Row count from `layout.grid.rows`, else the number of distinct yaxis domains, so stacked subplots get proportional… | `src/frontend/components/content/plotTheme.ts:25-37` |
| [`themedPlotLayout`](#interface-themedPlotLayout) | function | ×1 | ×1 | Model layout over themed defaults. Sizing, transparent backgrounds and axis colors are always themed. | `src/frontend/components/content/plotTheme.ts:62-102` |
| [`withoutModelSizing`](#interface-withoutModelSizing) | function | ×1 | ×1 | The model's layout without its sizing: sizing comes from the measured host, never from the model. | `src/frontend/components/content/plotTheme.ts:45-47` |
| [`PlotTheme`](#interface-PlotTheme) | interface | ×0 | ×0 | App colors a plot is themed with, read from the CSS variables. | `src/frontend/components/content/plotTheme.ts:4-10` |

<a id="interface-chartHeightFor"></a>

**`chartHeightFor`** · `src/frontend/components/content/plotTheme.ts:40-42` · function · ×1 files · ×1 uses

```ts
export function chartHeightFor(width: number, rows: number)
```

Per-row height: 0.6 aspect ratio clamped to 300-560px

<a id="interface-readPlotTheme"></a>

**`readPlotTheme`** · `src/frontend/components/content/plotTheme.ts:50-59` · function · ×1 files · ×1 uses

```ts
export function readPlotTheme(isLight: boolean): PlotTheme
```

The app theme from the document's CSS variables.

<a id="interface-subplotRowsFor"></a>

**`subplotRowsFor`** · `src/frontend/components/content/plotTheme.ts:25-37` · function · ×1 files · ×1 uses

```ts
export function subplotRowsFor(layout: PlotLayout | undefined)
```

Row count from `layout.grid.rows`, else the number of distinct yaxis domains, so stacked subplots get proportional height.

<a id="interface-themedPlotLayout"></a>

**`themedPlotLayout`** · `src/frontend/components/content/plotTheme.ts:62-102` · function · ×1 files · ×1 uses

```ts
export function themedPlotLayout(modelLayout: PlotLayout, { isLight, ink, surfaceElevated, grid, sansFont }: PlotTheme, size: { width: number; height: number } | null): PlotLayout
```

Model layout over themed defaults. Sizing, transparent backgrounds and axis colors are always themed.

<a id="interface-withoutModelSizing"></a>

**`withoutModelSizing`** · `src/frontend/components/content/plotTheme.ts:45-47` · function · ×1 files · ×1 uses

```ts
export function withoutModelSizing(layout: PlotLayout | undefined): PlotLayout
```

The model's layout without its sizing: sizing comes from the measured host, never from the model.

<a id="interface-PlotTheme"></a>

**`PlotTheme`** · `src/frontend/components/content/plotTheme.ts:4-10` · interface · ×0 files · ×0 uses

```ts
export interface PlotTheme
```

App colors a plot is themed with, read from the CSS variables.
