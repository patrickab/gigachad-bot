# `templates/latex/presentation/primitives/process`

Ready-made LaTeX slides for things that unfold over time: a sequence of steps and a project timeline.

Each file is one example slide that the slide picker offers and the example deck shows. The slides fill in content and centre it in the frame; the drawing is done by environments of the presentation theme.

## Boundaries

- Every file starts with a line `% <Label>: <purpose>` followed by exactly one frame, else it is skipped
- The build script opens a deck subsection at each of the two files: the build stops when either is skipped or renamed beyond its number

## Parent

- [`templates/latex/presentation/primitives/`](../primitives.md)

## Contents

| Name                                      | Description |
| ----------------------------------------- | --- |
| [`01-steps.tex`](process/01-steps.tex.md) | Slide pattern: a sequence of numbered steps on one rail, moving on one step per click. |
| [`02-gantt.tex`](process/02-gantt.tex.md) | Slide pattern: a project timeline with task bars, milestones and a mark for today. |
