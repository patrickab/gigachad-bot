# `templates/latex/AGENTS.md`

Rules for changing the LaTeX template sets: what a set contains, how slides are named and what to rebuild.

A template set is a folder from which the app starts a new LaTeX document. The app and the build script both read these folders by convention, and this guide states that convention for whoever edits them.

Consumes:
- The conventions `src/lib/host_files/latex_templates.py` and `render.py` rely on

Provides:
- The format of `template.toml` and of a slide pattern file, called a primitive
- The steps after a change: run `render.py`, check `example.pdf`, commit the example and the previews

Invariants:
- `example.tex`, `example.pdf` and `previews/` are generated and never edited by hand
- Slide rules every theme shares live in `templates/workbench/latex.md`; the themes' `STYLE.md` files repeat some of them, such as the source right under what it backs

Facts:
- Every project owns a copy of its theme files, so a fix in the templates never reaches existing projects; this is kept on purpose
- A set counts as a presentation because it has a `primitives/` folder, not because it says so
- `render.py` skips the draft and letter sets: a change there is checked by building a copy of the skeleton with `latexmk -pdf`

## Directory

- [`templates/latex/`](../latex.md)
