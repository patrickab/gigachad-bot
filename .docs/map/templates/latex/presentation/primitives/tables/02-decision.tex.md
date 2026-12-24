# `templates/latex/presentation/primitives/tables/02-decision.tex`

Slide pattern: options rated against criteria with filled circles, ending in when to pick each.

Consumes:
- The theme's table environment and its rating circle, filled in quarters from 0 to 4

Provides:
- The pattern `tables/decision`

Invariants:
- Options are the columns and criteria the rows, the other way round than in the data table
- Line 1 is `% <Label>: <purpose>` followed by exactly one frame, else the file is skipped

Facts:
- The build script opens the subsection "Decisions" at this id: renaming the file, other than its number, stops the build

## Directory

- [`templates/latex/presentation/primitives/tables/`](../tables.md)
