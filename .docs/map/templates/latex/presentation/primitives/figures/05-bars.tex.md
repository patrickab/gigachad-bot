# `templates/latex/presentation/primitives/figures/05-bars.tex`

Slide pattern: a few named values as horizontal bars, with one bar in the accent colour.

Consumes:
- The theme's bar and focus styles for pgfplots

Provides:
- The pattern `figures/bars`

Invariants:
- Every bar's name must also stand in the axis' list of names, whose first entry is drawn at the top
- Coordinates are written value first, then name
- Line 1 is `% <Label>: <purpose>` followed by exactly one frame, else the file is skipped

## Directory

- [`templates/latex/presentation/primitives/figures/`](../figures.md)
