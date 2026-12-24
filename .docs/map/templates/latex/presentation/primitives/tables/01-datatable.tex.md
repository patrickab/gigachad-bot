# `templates/latex/presentation/primitives/tables/01-datatable.tex`

Slide pattern: a table of options against measured values, with the winning row tinted.

Consumes:
- The theme's table environment and its header and winner-row macros

Provides:
- The pattern `tables/datatable`

Invariants:
- Rows are sorted best first, and the subtitle says which direction is better
- The winner-row macro stands at the start of its row
- Line 1 is `% <Label>: <purpose>` followed by exactly one frame, else the file is skipped

Facts:
- The build script opens the subsection "Results" at this id: renaming the file, other than its number, stops the build

## Directory

- [`templates/latex/presentation/primitives/tables/`](../tables.md)
