# `templates/latex/presentation/primitives/numbers/03-keyequation.tex`

Slide pattern: one large equation with every term named below it and one term highlighted.

Consumes:
- The theme's key-equation environment and its macros for naming and highlighting terms

Provides:
- The pattern `numbers/keyequation`

Invariants:
- Every term of the equation is named; without that the equation does not earn a slide
- Line 1 is `% <Label>: <purpose>` followed by exactly one frame, else the file is skipped

Facts:
- The build script opens the subsection "Equations" at this id: renaming the file, other than its number, stops the build

## Directory

- [`templates/latex/presentation/primitives/numbers/`](../numbers.md)
