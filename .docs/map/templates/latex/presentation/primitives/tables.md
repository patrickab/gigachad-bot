# `templates/latex/presentation/primitives/tables`

Ready-made LaTeX slides that compare options in a table, by measured values or by ratings against criteria.

Each file is one example slide that the slide picker offers and the example deck shows. Both use the table environment of the presentation theme but are laid out in opposite directions: options are the rows when values are compared and the columns when a decision is prepared.

## Boundaries

- Every file starts with a line `% <Label>: <purpose>` followed by exactly one frame, else it is skipped
- The build script opens a deck subsection at each of the two files: the build stops when either is skipped or renamed beyond its number

## Parent

- [`templates/latex/presentation/primitives/`](../primitives.md)

## Contents

| Name                                             | Description |
| ------------------------------------------------ | --- |
| [`01-datatable.tex`](tables/01-datatable.tex.md) | Slide pattern: a table of options against measured values, with the winning row tinted. |
| [`02-decision.tex`](tables/02-decision.tex.md)   | Slide pattern: options rated against criteria with filled circles, ending in when to pick each. |
