# `templates/latex/presentation/primitives/figures`

Ready-made LaTeX slides built around an image or a chart: full-page, annotated, compared or as proof of a claim.

Each file is one example slide that the slide picker offers and the example deck shows. The slides fill in content and choose their frame options, and `02-evidence.tex` sets its own columns; the rest of their look comes from the macros and chart styles of the presentation theme.

## Boundaries

- Every file starts with a line `% <Label>: <purpose>` followed by exactly one frame, else it is skipped
- The build script opens deck subsections at `01-fullbleed.tex` and `04-chart.tex`: the build stops when either is skipped or renamed beyond its number

## Parent

- [`templates/latex/presentation/primitives/`](../primitives.md)

## Contents

| Name                                              | Description |
| ------------------------------------------------- | --- |
| [`01-fullbleed.tex`](figures/01-fullbleed.tex.md) | Slide pattern: one image fills the whole slide, with a short claim on a band at the lower left. |
| [`02-evidence.tex`](figures/02-evidence.tex.md)   | Slide pattern: a claim in words on the left, the figure, table or chart that proves it on the right. |
| [`03-annotated.tex`](figures/03-annotated.tex.md) | Slide pattern: numbered markers on a figure with matching notes beside it, revealed one by one. |
| [`04-chart.tex`](figures/04-chart.tex.md)         | Slide pattern: a line chart with labels at the line ends and one series in the accent colour. |
| [`05-bars.tex`](figures/05-bars.tex.md)           | Slide pattern: a few named values as horizontal bars, with one bar in the accent colour. |
| [`06-figrow.tex`](figures/06-figrow.tex.md)       | Slide pattern: equally sized images side by side for comparison, one caption each. |
