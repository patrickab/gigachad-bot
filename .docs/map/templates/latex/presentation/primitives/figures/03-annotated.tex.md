# `templates/latex/presentation/primitives/figures/03-annotated.tex`

Slide pattern: numbered markers on a figure with matching notes beside it, revealed one by one.

Consumes:
- The theme's annotated-figure environment, which numbers the markers itself

Provides:
- The pattern `figures/annotated`

Invariants:
- Marker positions are fractions of the figure's width and height, measured from the lower left
- Line 1 is `% <Label>: <purpose>` followed by exactly one frame, else the file is skipped

Facts:
- The slide spans several PDF pages through its overlays; its preview shows the last one

## Directory

- [`templates/latex/presentation/primitives/figures/`](../figures.md)
