# `templates/latex/presentation/primitives/process/02-gantt.tex`

Slide pattern: a project timeline with task bars, milestones and a mark for today.

Consumes:
- The theme's Gantt chart environment

Provides:
- The pattern `process/gantt`

Invariants:
- Tasks name their first and last time unit, both included; a milestone sits at the end of its unit
- Line 1 is `% <Label>: <purpose>` followed by exactly one frame, else the file is skipped

Facts:
- The optional number is the time elapsed so far: it places the mark and fills bars and milestones up to it; without it there is no mark
- The build script opens the subsection "Timelines" at this id: renaming the file, other than its number, stops the build

## Directory

- [`templates/latex/presentation/primitives/process/`](../process.md)
