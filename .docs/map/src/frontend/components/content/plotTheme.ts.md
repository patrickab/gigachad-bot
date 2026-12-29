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

## Imports

- [`src/frontend/lib/theme/customTheme.ts`](../../lib/theme/customTheme.ts.md)

## Imported by

- [`src/frontend/components/content/PlotElement.tsx`](PlotElement.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PlotTheme`](#interface-PlotTheme) | interface | ×1 | ×1 |  | `src/frontend/components/content/plotTheme.ts:6-19` |
| [`chartHeightFor`](#interface-chartHeightFor) | function | ×1 | ×1 |  | `src/frontend/components/content/plotTheme.ts:47-49` |
| [`readPlotTheme`](#interface-readPlotTheme) | function | ×1 | ×1 |  | `src/frontend/components/content/plotTheme.ts:282-294` |
| [`reportFigure`](#interface-reportFigure) | function | ×1 | ×1 | The figure on white in the colors it was written in, with every change the user made to the drawn one, such as zoom or… | `src/frontend/components/content/plotTheme.ts:397-405` |
| [`subplotRowsFor`](#interface-subplotRowsFor) | function | ×1 | ×1 | How many rows of subplots a layout stacks. | `src/frontend/components/content/plotTheme.ts:33-45` |
| [`themedPlotLayout`](#interface-themedPlotLayout) | function | ×1 | ×1 | A layout with adapted colors over the theme's defaults. It cannot override size, backgrounds, text, axis and control… | `src/frontend/components/content/plotTheme.ts:302-345` |
| [`withAppColors`](#interface-withAppColors) | function | ×1 | ×1 | A figure made for white paper in the app's colors. Color scales stay as written, for they encode data, and so does what… | `src/frontend/components/content/plotTheme.ts:250-265` |
| [`withoutModelSizing`](#interface-withoutModelSizing) | function | ×1 | ×1 |  | `src/frontend/components/content/plotTheme.ts:51-53` |
| [`DrawnFigure`](#interface-DrawnFigure) | interface | ×0 | ×0 | The figure as Plotly holds it now, with everything the user changed in it. | `src/frontend/components/content/plotTheme.ts:352` |
| [`WrittenFigure`](#interface-WrittenFigure) | interface | ×0 | ×0 | What a script wrote of a figure. | `src/frontend/components/content/plotTheme.ts:247` |

<a id="interface-PlotTheme"></a>

**`PlotTheme`** · `src/frontend/components/content/plotTheme.ts:6-19` · interface · ×1 files · ×1 uses

```ts
export interface PlotTheme
```

<a id="interface-chartHeightFor"></a>

**`chartHeightFor`** · `src/frontend/components/content/plotTheme.ts:47-49` · function · ×1 files · ×1 uses

```ts
export function chartHeightFor(width: number, rows: number)
```

<a id="interface-readPlotTheme"></a>

**`readPlotTheme`** · `src/frontend/components/content/plotTheme.ts:282-294` · function · ×1 files · ×1 uses

```ts
export function readPlotTheme(isLight: boolean): PlotTheme
```

<a id="interface-reportFigure"></a>

**`reportFigure`** · `src/frontend/components/content/plotTheme.ts:397-405` · function · ×1 files · ×1 uses

```ts
export function reportFigure(figure: WrittenFigure, drawn: DrawnFigure, theme: PlotTheme, size: { width: number; height: number })
```

The figure on white in the colors it was written in, with every change the user made to the drawn one, such as zoom or camera.
`theme` and `size` are those it was drawn with.

<a id="interface-subplotRowsFor"></a>

**`subplotRowsFor`** · `src/frontend/components/content/plotTheme.ts:33-45` · function · ×1 files · ×1 uses

```ts
export function subplotRowsFor(layout: PlotLayout | undefined)
```

How many rows of subplots a layout stacks.

<a id="interface-themedPlotLayout"></a>

**`themedPlotLayout`** · `src/frontend/components/content/plotTheme.ts:302-345` · function · ×1 files · ×1 uses

```ts
export function themedPlotLayout(modelLayout: PlotLayout, theme: PlotTheme, size: { width: number; height: number } | null): PlotLayout
```

A layout with adapted colors over the theme's defaults. It cannot override size, backgrounds, text, axis and control colors.

<a id="interface-withAppColors"></a>

**`withAppColors`** · `src/frontend/components/content/plotTheme.ts:250-265` · function · ×1 files · ×1 uses

```ts
export function withAppColors({ data, layout, frames }: WrittenFigure, theme: PlotTheme): WrittenFigure
```

A figure made for white paper in the app's colors. Color scales stay as written, for they encode data, and so does what stands on them.

<a id="interface-withoutModelSizing"></a>

**`withoutModelSizing`** · `src/frontend/components/content/plotTheme.ts:51-53` · function · ×1 files · ×1 uses

```ts
export function withoutModelSizing(layout: PlotLayout | undefined): PlotLayout
```

<a id="interface-DrawnFigure"></a>

**`DrawnFigure`** · `src/frontend/components/content/plotTheme.ts:352` · interface · ×0 files · ×0 uses

```ts
export interface DrawnFigure
```

The figure as Plotly holds it now, with everything the user changed in it.

<a id="interface-WrittenFigure"></a>

**`WrittenFigure`** · `src/frontend/components/content/plotTheme.ts:247` · interface · ×0 files · ×0 uses

```ts
export interface WrittenFigure
```

What a script wrote of a figure.
