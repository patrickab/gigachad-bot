# `templates/latex/presentation/primitives/process/01-steps.tex`

Slide pattern: a sequence of numbered steps on one rail, moving on one step per click.

Consumes:
- The theme's steps environment

Provides:
- The pattern `process/steps`, for sequences and pipelines

Invariants:
- Line 1 is `% <Label>: <purpose>` followed by exactly one frame, else the file is skipped

Facts:
- An optional number freezes that step as the current one, and `[0]` shows a plain pipeline without clicks
- The build script opens the subsection "Steps" at this id: renaming the file, other than its number, stops the build

## Directory

- [`templates/latex/presentation/primitives/process/`](../process.md)
