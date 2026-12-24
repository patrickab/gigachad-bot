# `src/frontend/components/content/plotTheme.ts`

Decides the colors, height and layout defaults of the app's Plotly charts so they match the app's theme.

Consumes:
- The app's CSS variables for ink, surface, grid and font
- The chart layout the model or a notebook's code wrote, in Plotly's format

Provides:
- A merged layout in which sizing, transparent backgrounds, text style and axis line colors come from the app and most other choices stay the model's
- A chart height that grows with the number of stacked subplot rows

Invariants:
- The model's width, height and autosize are dropped: size comes from the measured host, and the inline height also from the layout's number of subplot rows

Facts:
- The model may override margins, trace colors, legend and hover label, but not the grid, zero and line colors of x and y axes and of the first 3D scene, the base font's family, size and color, or the paper and plot backgrounds
- The layout's `hovermode` is always off, whatever the model's layout says; a `hovermode` the model sets inside the 3D scene is kept
- 3D walls stay off because WebGL composites translucent walls on a transparent scene as near-white
- Subplot rows come from the layout's grid, else from the count of distinct vertical axis domains, so side-by-side plots count as one row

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
