# `templates/latex/draft/beamerthemedraft.sty`

Plain slide theme for drafting a talk, with placeholders for planned visuals and open questions.

It keeps a deck deliberately unstyled while its content is being settled. Structure is already visible: every section opens a chapter slide with the agenda. The deck later moves to the presentation theme.

Consumes:
- pdfLaTeX with the Beamer, TikZ and pdfpc packages

Provides:
- Macros for a planned visual, an open question and a source line
- Speaker notes stored as hidden PDF annotations for presenter views, never printed and never a page

Invariants:
- Names starting with `\draft@` are internal; everything a slide uses has a plain name

Facts:
- The planned-visual and open-question macros do not exist in the presentation theme: a deck that still uses them fails to build after the switch
- The note command is redefined under pdfLaTeX because pdfpc writes raw bytes there, which breaks umlauts
- The presentation theme holds the same note workaround in a copy of its own

## Directory

- [`templates/latex/draft/`](../draft.md)
