# `templates/latex`

Starting templates for the LaTeX documents users create in the app: draft talks, polished slide decks and letters.

Each subdirectory is a template set: a skeleton document plus the theme or design files a new document is started from. A talk can begin in the draft set, where only the content counts, and move to the presentation set once its story is settled; letters stand on their own.

The app finds the sets by folder convention and gives each document created from a set its own copy of the theme or design files, so a later fix to those files does not reach the copies in existing documents; the style guides and slide patterns are read from here, so a change to them also reaches existing decks. For sets with ready-made slide patterns, a developer runs the build script by hand after a change; it cuts the patterns into the skeleton and produces the example deck that agents copy from and the preview images shown in the app's slide picker. If LaTeX fails to compile that deck, the example's new source is left beside the old PDF.

## Boundaries

- The folder layout and `template.toml` format are a contract with `src/lib/latex_templates.py`, which reads the sets for the app and the build script
- Slide rules shared by all themes belong in `templates/workbench/latex.md`; a set's `STYLE.md` adds that theme's own rules and repeats some shared ones, such as the source right under what it backs
- Generated examples and previews are never edited by hand, only rebuilt

## Where to change

- Add or change a ready-made slide pattern, then rebuild the example deck and previews: `templates/latex/presentation/primitives`, `templates/latex/render.py`
- Add a new template set or change what a set must contain: `templates/latex/AGENTS.md`
- Change how the slide picker's preview images are produced: `templates/latex/render.py`

## Parent

- [`templates/`](../templates.md)

## Contents

| Name                                     | Description |
| ---------------------------------------- | --- |
| [`draft/`](latex/draft.md)               | LaTeX template for drafting a talk: plain slides that settle the content before any design work. |
| [`letter/`](latex/letter.md)             | LaTeX template for German business letters (DIN 5008) with the sender's details already filled in. |
| [`presentation/`](latex/presentation.md) | LaTeX template for polished slide decks: the theme, ready-made slide patterns and the guide for using them. |
| [`AGENTS.md`](latex/AGENTS.md.md)        | Rules for changing the LaTeX template sets: what a set contains, how slides are named and what to rebuild. |
| [`render.py`](latex/render.py.md)        | Command that builds the example deck and the slide preview images of every presentation template set. |

## Entry points

- [`templates/latex/render.py`](latex/render.py.md) — Command `python templates/latex/render.py [set ...]`: rebuilds example decks and slide previews

## Imports from

- [`src/lib/host_files/`](../src/lib/host_files.md)
