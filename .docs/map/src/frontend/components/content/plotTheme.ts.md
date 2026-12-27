# `src/frontend/components/content/plotTheme.ts`

Decides the colors, height and layout defaults of the app's Plotly charts so they match the app's theme.

Consumes:
- The app's CSS variables for ink, surface, grid, font and the lightness range of trace colors
- The chart layout the model or a notebook's code wrote, in Plotly's format

Provides:
- A merged layout in which sizing, transparent backgrounds, text style and axis line colors come from the app
- Hardcoded blacks, whites and neutrals of a figure replaced by the app's colors; color scales stay
- A chart height that grows with the number of stacked subplot rows

Invariants:
- The model's width, height and autosize are dropped: size comes from the measured host

Facts:
- Trace colors are computed from fixed hues, with lightness clamped into the theme's range
- The layout's `hovermode` is always off
- 3D walls stay off because WebGL composites translucent walls on a transparent scene as near-white

## Directory

- [`src/frontend/components/content/`](../content.md)

## Imported by

- [`src/frontend/components/content/PlotElement.tsx`](PlotElement.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`chartHeightFor`](#interface-chartHeightFor) | function | ×1 | ×1 | Per-row height: 0.6 aspect ratio clamped to 300-560px | `src/frontend/components/content/plotTheme.ts:48-50` |
| [`readPlotTheme`](#interface-readPlotTheme) | function | ×1 | ×2 | The app theme from the document's CSS variables. | `src/frontend/components/content/plotTheme.ts:147-158` |
| [`subplotRowsFor`](#interface-subplotRowsFor) | function | ×1 | ×1 | Row count from `layout.grid.rows`, else the number of distinct vertical domains of y axes and 3D scenes, so stacked… | `src/frontend/components/content/plotTheme.ts:33-45` |
| [`themedPlotLayout`](#interface-themedPlotLayout) | function | ×1 | ×1 | Model layout over themed defaults. Sizing, transparent backgrounds, axis and control colors are always themed. | `src/frontend/components/content/plotTheme.ts:167-211` |
| [`withAppNeutrals`](#interface-withAppNeutrals) | function | ×1 | ×1 | A part of a figure (traces, layout, frames) with its hardcoded blacks and whites in the app's colors. Color scales stay… | `src/frontend/components/content/plotTheme.ts:119-134` |
| [`withoutModelSizing`](#interface-withoutModelSizing) | function | ×1 | ×1 | The model's layout without its sizing: sizing comes from the measured host, never from the model. | `src/frontend/components/content/plotTheme.ts:53-55` |
| [`PlotTheme`](#interface-PlotTheme) | interface | ×0 | ×0 | App colors a plot is themed with, read from the CSS variables. | `src/frontend/components/content/plotTheme.ts:4-15` |

<a id="interface-chartHeightFor"></a>

**`chartHeightFor`** · `src/frontend/components/content/plotTheme.ts:48-50` · function · ×1 files · ×1 uses

```ts
export function chartHeightFor(width: number, rows: number)
```

Per-row height: 0.6 aspect ratio clamped to 300-560px

<a id="interface-readPlotTheme"></a>

**`readPlotTheme`** · `src/frontend/components/content/plotTheme.ts:147-158` · function · ×1 files · ×2 uses

```ts
export function readPlotTheme(isLight: boolean): PlotTheme
```

The app theme from the document's CSS variables.

<a id="interface-subplotRowsFor"></a>

**`subplotRowsFor`** · `src/frontend/components/content/plotTheme.ts:33-45` · function · ×1 files · ×1 uses

```ts
export function subplotRowsFor(layout: PlotLayout | undefined)
```

Row count from `layout.grid.rows`, else the number of distinct vertical domains of y axes and 3D scenes, so stacked subplots get proportional height.

<a id="interface-themedPlotLayout"></a>

**`themedPlotLayout`** · `src/frontend/components/content/plotTheme.ts:167-211` · function · ×1 files · ×1 uses

```ts
export function themedPlotLayout(writtenLayout: PlotLayout, theme: PlotTheme, size: { width: number; height: number } | null): PlotLayout
```

Model layout over themed defaults. Sizing, transparent backgrounds, axis and control colors are always themed.

<a id="interface-withAppNeutrals"></a>

**`withAppNeutrals`** · `src/frontend/components/content/plotTheme.ts:119-134` · function · ×1 files · ×1 uses

```ts
export function withAppNeutrals<T>(part: T, theme: PlotTheme, path: readonly string[] = []): T
```

A part of a figure (traces, layout, frames) with its hardcoded blacks and whites in the app's colors.
Color scales stay as written: their colors encode data.

<a id="interface-withoutModelSizing"></a>

**`withoutModelSizing`** · `src/frontend/components/content/plotTheme.ts:53-55` · function · ×1 files · ×1 uses

```ts
export function withoutModelSizing(layout: PlotLayout | undefined): PlotLayout
```

The model's layout without its sizing: sizing comes from the measured host, never from the model.

<a id="interface-PlotTheme"></a>

**`PlotTheme`** · `src/frontend/components/content/plotTheme.ts:4-15` · interface · ×0 files · ×0 uses

```ts
export interface PlotTheme
```

App colors a plot is themed with, read from the CSS variables.
