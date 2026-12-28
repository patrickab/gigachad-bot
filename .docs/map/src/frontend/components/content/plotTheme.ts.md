# `src/frontend/components/content/plotTheme.ts`

Decides the colors, height and layout defaults of the app's Plotly charts so they match the app's theme.

Consumes:
- The app's CSS variables for ink, surface, grid, font and the lightness range of trace colors
- The chart layout the model or a notebook's code wrote, in Plotly's format

Provides:
- A merged layout in which sizing, transparent backgrounds, text style and axis line colors come from the app
- On a dark theme a figure's hardcoded colors are turned around to the same contrast against the card, and pure black, white and Plotly's template ink become the app's; color scales and what is drawn over a heatmap-like field keep their colors
- A chart height that grows with the number of stacked subplot rows

Invariants:
- The model's width, height and autosize are dropped: size comes from the measured host
- The report look (`REPORT_THEME`) is meant to match `_paper_layout` in `src/lib/assistant/plot_image.py`, which draws the image the model sees: change both together
- `reportFigure` finds the user's changes by comparing the drawn figure with what Plotly was given, so it needs the theme and size the plot was drawn with

Facts:
- Trace colors are computed from fixed hues, with lightness clamped into the theme's range
- The layout's `hovermode` is always off
- 3D walls stay off because WebGL composites translucent walls on a transparent scene as near-white
- On a dark card one contrast rule turns every color around: a rule for a single color would make a label and its box no longer fit together

## Directory

- [`src/frontend/components/content/`](../content.md)

## Imported by

- [`src/frontend/components/content/PlotElement.tsx`](PlotElement.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`chartHeightFor`](#interface-chartHeightFor) | function | ×1 | ×1 | Per-row height: 0.6 aspect ratio clamped to 300-560px | `src/frontend/components/content/plotTheme.ts:50-52` |
| [`readPlotTheme`](#interface-readPlotTheme) | function | ×1 | ×3 | The app theme from the document's CSS variables. | `src/frontend/components/content/plotTheme.ts:307-319` |
| [`reportFigure`](#interface-reportFigure) | function | ×1 | ×1 | The figure in the colors it was written in, showing what the user sees of it. Plotly writes every change of the user… | `src/frontend/components/content/plotTheme.ts:425-433` |
| [`subplotRowsFor`](#interface-subplotRowsFor) | function | ×1 | ×1 | Row count from `layout.grid.rows`, else the number of distinct vertical domains of y axes and 3D scenes, so stacked… | `src/frontend/components/content/plotTheme.ts:35-47` |
| [`themedPlotLayout`](#interface-themedPlotLayout) | function | ×1 | ×1 | A layout, its colors already adapted, over themed defaults. Sizing, transparent backgrounds, axis and control colors… | `src/frontend/components/content/plotTheme.ts:328-371` |
| [`withAppColors`](#interface-withAppColors) | function | ×1 | ×1 | A figure made for white paper in the colors of the app's theme. Color scales and color bars stay as written, for their… | `src/frontend/components/content/plotTheme.ts:274-289` |
| [`withoutModelSizing`](#interface-withoutModelSizing) | function | ×1 | ×1 | The model's layout without its sizing: sizing comes from the measured host, never from the model. | `src/frontend/components/content/plotTheme.ts:55-57` |
| [`DrawnFigure`](#interface-DrawnFigure) | interface | ×0 | ×0 | The figure as Plotly holds it now, with everything the user changed in it. | `src/frontend/components/content/plotTheme.ts:379` |
| [`PlotTheme`](#interface-PlotTheme) | interface | ×0 | ×0 | App colors a plot is themed with, read from the CSS variables. | `src/frontend/components/content/plotTheme.ts:4-17` |
| [`WrittenFigure`](#interface-WrittenFigure) | interface | ×0 | ×0 | What a script wrote of a figure. | `src/frontend/components/content/plotTheme.ts:268` |

<a id="interface-chartHeightFor"></a>

**`chartHeightFor`** · `src/frontend/components/content/plotTheme.ts:50-52` · function · ×1 files · ×1 uses

```ts
export function chartHeightFor(width: number, rows: number)
```

Per-row height: 0.6 aspect ratio clamped to 300-560px

<a id="interface-readPlotTheme"></a>

**`readPlotTheme`** · `src/frontend/components/content/plotTheme.ts:307-319` · function · ×1 files · ×3 uses

```ts
export function readPlotTheme(isLight: boolean): PlotTheme
```

The app theme from the document's CSS variables.

<a id="interface-reportFigure"></a>

**`reportFigure`** · `src/frontend/components/content/plotTheme.ts:425-433` · function · ×1 files · ×1 uses

```ts
export function reportFigure(figure: WrittenFigure, drawn: DrawnFigure, theme: PlotTheme, size: { width: number; height: number })
```

The figure in the colors it was written in, showing what the user sees of it.
Plotly writes every change of the user into its own copy (zoom, camera, legend, buttons, sliders, frames), so the export takes over
all that differs from what it was given to draw, instead of a list of known changes.

<a id="interface-subplotRowsFor"></a>

**`subplotRowsFor`** · `src/frontend/components/content/plotTheme.ts:35-47` · function · ×1 files · ×1 uses

```ts
export function subplotRowsFor(layout: PlotLayout | undefined)
```

Row count from `layout.grid.rows`, else the number of distinct vertical domains of y axes and 3D scenes, so stacked subplots get proportional height.

<a id="interface-themedPlotLayout"></a>

**`themedPlotLayout`** · `src/frontend/components/content/plotTheme.ts:328-371` · function · ×1 files · ×1 uses

```ts
export function themedPlotLayout(modelLayout: PlotLayout, theme: PlotTheme, size: { width: number; height: number } | null): PlotLayout
```

A layout, its colors already adapted, over themed defaults. Sizing, transparent backgrounds, axis and control colors are always themed.

<a id="interface-withAppColors"></a>

**`withAppColors`** · `src/frontend/components/content/plotTheme.ts:274-289` · function · ×1 files · ×1 uses

```ts
export function withAppColors({ data, layout, frames }: WrittenFigure, theme: PlotTheme): WrittenFigure
```

A figure made for white paper in the colors of the app's theme.
Color scales and color bars stay as written, for their colors encode data, and so does all that is drawn or written on them.

<a id="interface-withoutModelSizing"></a>

**`withoutModelSizing`** · `src/frontend/components/content/plotTheme.ts:55-57` · function · ×1 files · ×1 uses

```ts
export function withoutModelSizing(layout: PlotLayout | undefined): PlotLayout
```

The model's layout without its sizing: sizing comes from the measured host, never from the model.

<a id="interface-DrawnFigure"></a>

**`DrawnFigure`** · `src/frontend/components/content/plotTheme.ts:379` · interface · ×0 files · ×0 uses

```ts
export interface DrawnFigure
```

The figure as Plotly holds it now, with everything the user changed in it.

<a id="interface-PlotTheme"></a>

**`PlotTheme`** · `src/frontend/components/content/plotTheme.ts:4-17` · interface · ×0 files · ×0 uses

```ts
export interface PlotTheme
```

App colors a plot is themed with, read from the CSS variables.

<a id="interface-WrittenFigure"></a>

**`WrittenFigure`** · `src/frontend/components/content/plotTheme.ts:268` · interface · ×0 files · ×0 uses

```ts
export interface WrittenFigure
```

What a script wrote of a figure.
