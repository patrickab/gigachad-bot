# `templates/latex/presentation/example.tex`

Generated example deck that shows every slide pattern of the presentation theme once.

It gives people and agents one source to copy any frame from, and its PDF is where the preview images of the slide picker are taken from.

Consumes:
- The skeleton and the slide patterns, assembled by `templates/latex/render.py`

Provides:
- Working frames for each pattern, grouped into chapters by kind

Invariants:
- Never edited by hand: the next run of the build script overwrites it

## Directory

- [`templates/latex/presentation/`](../presentation.md)
