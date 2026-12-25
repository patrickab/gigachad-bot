# `templates/latex/presentation/primitives/text`

Ready-made LaTeX slides that make their point in words: bullet list, idea cards, a single statement, references.

Each file is one example slide that the slide picker offers and the example deck shows. The slides fill in content and choose their frame options; the rest of their look comes from the presentation theme. The references are typed by hand and not linked to the short sources named on other slides.

## Boundaries

- Every file starts with a line `% <Label>: <purpose>` followed by exactly one frame, else it is skipped
- The build script opens deck subsections at `01-bullets.tex`, `03-statement.tex` and `04-references.tex`: the build stops when any of them is skipped or renamed beyond its number

## Parent

- [`templates/latex/presentation/primitives/`](../primitives.md)

## Contents

| Name                                             | Description |
| ------------------------------------------------ | --- |
| [`01-bullets.tex`](text/01-bullets.tex.md)       | Slide pattern: a short bullet list of causes and their effects. |
| [`02-cards.tex`](text/02-cards.tex.md)           | Slide pattern: two to four parallel ideas as cards of equal height, each with a few short points. |
| [`03-statement.tex`](text/03-statement.tex.md)   | Slide pattern: one large sentence alone on the slide, for a thesis or a quote. |
| [`04-references.tex`](text/04-references.tex.md) | Slide pattern: the full reference for every source named on the slides, up to six per slide. |
