# `templates/latex/presentation/primitives/figures/04-chart.tex`

Slide pattern: a line chart with labels at the line ends and one series in the accent colour.

Consumes:
- The theme's chart, focus and label styles for pgfplots

Provides:
- The pattern `figures/chart`

Invariants:
- Lines are labelled at their end instead of in a legend, and unit and direction stand in the subtitle
- Line 1 is `% <Label>: <purpose>` followed by exactly one frame, else the file is skipped

Facts:
- The build script opens the subsection "Charts and sets" at this id: renaming the file, other than its number, stops the build

## Directory

- [`templates/latex/presentation/primitives/figures/`](../figures.md)
