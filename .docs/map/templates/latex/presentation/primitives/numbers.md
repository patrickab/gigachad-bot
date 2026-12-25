# `templates/latex/presentation/primitives/numbers`

Ready-made LaTeX slides whose message is a number or an equation: key figures, one large value, explained formulas.

Each file is one example slide that the slide picker offers and the example deck shows. The slides fill in content, centre it in the frame and in one case set a gap; the rest of their look comes from the macros and environments of the presentation theme.

## Boundaries

- Every file starts with a line `% <Label>: <purpose>` followed by exactly one frame, else it is skipped
- The build script opens deck subsections at `01-hero.tex` and `03-keyequation.tex`: the build stops when either is skipped or renamed beyond its number

## Parent

- [`templates/latex/presentation/primitives/`](../primitives.md)

## Contents

| Name                                                  | Description |
| ----------------------------------------------------- | --- |
| [`01-hero.tex`](numbers/01-hero.tex.md)               | Slide pattern: one very large number with a line saying what it measures. |
| [`02-keyfigures.tex`](numbers/02-keyfigures.tex.md)   | Slide pattern: two or three key numbers side by side, optionally with a bar against a reference. |
| [`03-keyequation.tex`](numbers/03-keyequation.tex.md) | Slide pattern: one large equation with every term named below it and one term highlighted. |
| [`04-equations.tex`](numbers/04-equations.tex.md)     | Slide pattern: two or three related equations as rows, each with its name on the left. |
