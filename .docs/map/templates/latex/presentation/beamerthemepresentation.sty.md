# `templates/latex/presentation/beamerthemepresentation.sty`

The polished slide theme: colours, fonts, agenda and chapter slides, and the macros every slide pattern uses.

A Beamer theme with a calm warm-paper look. It draws the agenda, a slide per chapter and the footer by itself from the deck's sections, and offers ready building blocks for numbers, tables, charts, images, steps and timelines. Every new deck gets its own copy.

Consumes:
- pdfLaTeX with Beamer, TikZ, pgfplots, tcolorbox, pdfpc and the Montserrat and EB Garamond fonts

Provides:
- Building blocks as an environment with one macro per entry, plus inline helpers
- Agenda, chapter slides, footer location and, with the `progress` option, a progress bar, all derived from the sections
- Speaker notes as hidden PDF annotations for presenter views

Invariants:
- The accent colour is set in one line, and what a slide marks as its focus uses it; the current chapter in the agenda, on chapter slides and in the progress bar is set off in ink tones instead
- Names starting with `\gc@` are internal; lengths starting with `\gc` and Beamer fonts are what a deck may tune

State:
- Agenda, chapter slides and progress bar read data of the previous LaTeX run, so several runs are needed until they are current

Facts:
- In `\hl`, `\muted`, `\subtle` and `\source` the colour is preceded by `\leavevmode` because a colour at the start of a table cell or top-aligned box pushes its baseline down; `\hd` and `\eyebrow` set theirs without it
- The space before a note is removed, since it would shift centred content
- Beamer's own table of contents is replaced: too many entries first drop the subsections, then shrink the agenda
- The step rail advances one click per step, counted from the pauses before it, unless a fixed step is given
- Tables switch to a font with equal-width digits so that numbers align

## Directory

- [`templates/latex/presentation/`](../presentation.md)
