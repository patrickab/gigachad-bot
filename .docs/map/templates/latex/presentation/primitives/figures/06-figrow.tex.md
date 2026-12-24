# `templates/latex/presentation/primitives/figures/06-figrow.tex`

Slide pattern: equally sized images side by side for comparison, one caption each.

Consumes:
- The theme's figure row, which divides the width by the number of images

Provides:
- The pattern `figures/figrow`

Invariants:
- Images show the same view at the same scale, else the comparison misleads
- Line 1 is `% <Label>: <purpose>` followed by exactly one frame, else the file is skipped

## Directory

- [`templates/latex/presentation/primitives/figures/`](../figures.md)
