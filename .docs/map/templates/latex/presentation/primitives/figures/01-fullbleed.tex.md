# `templates/latex/presentation/primitives/figures/01-fullbleed.tex`

Slide pattern: one image fills the whole slide, with a short claim on a band at the lower left.

Consumes:
- The theme's full-page image macro, which crops the image to fill the page

Provides:
- The pattern `figures/fullbleed` in the slide picker and the example deck

Invariants:
- The frame stays `[plain]`, so that no title or footer lies over the image
- Line 1 is `% <Label>: <purpose>` followed by exactly one frame, else the file is skipped

Facts:
- The build script opens the subsection "Single figures" at this id: renaming the file, other than its number, stops the build

## Directory

- [`templates/latex/presentation/primitives/figures/`](../figures.md)
