# `templates/latex/presentation/primitives/numbers/01-hero.tex`

Slide pattern: one very large number with a line saying what it measures.

Consumes:
- The theme's large-number macro

Provides:
- The pattern `numbers/hero`

Invariants:
- Line 1 is `% <Label>: <purpose>` followed by exactly one frame, else the file is skipped

Facts:
- The build script opens the subsection "Key figures" at this id: renaming the file, other than its number, stops the build

## Directory

- [`templates/latex/presentation/primitives/numbers/`](../numbers.md)
