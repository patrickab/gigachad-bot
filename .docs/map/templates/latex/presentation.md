# `templates/latex/presentation`

LaTeX template for polished slide decks: the theme, ready-made slide patterns and the guide for using them.

It keeps decks consistent: the style guide asks for every content slide to start from a ready pattern, called a primitive, instead of custom markup. A talk either starts here or moves here from the draft template once its content is settled.

A new deck starts from the skeleton and gets its own copy of the theme file, which draws the agenda, chapter slides and footer from the deck's sections. The LaTeX chat agent reads the style guide to pick the pattern that fits what a slide should say; users choose the same patterns in the app's slide picker. The build script `templates/latex/render.py` puts all patterns into the skeleton to generate the example deck, whose PDF supplies the picker's preview images.

## Boundaries

- Slide patterns supply the content and a few layout choices, such as column widths and gaps; the rest of how they look comes from the theme
- Rules shared by all LaTeX themes belong in the LaTeX agent's prompt, `templates/workbench/latex.md`, not in the style guide here
- `example.tex` is generated and never edited by hand

## Where to change

- Add or remove a slide pattern: `templates/latex/presentation/STYLE.md`, `templates/latex/presentation/primitives`
- Add a group of slide patterns or change the order of groups: `templates/latex/presentation/primitives`, `templates/latex/presentation/template.toml`
- Change colours, fonts, agenda or chapter slides of new decks: `templates/latex/presentation/beamerthemepresentation.sty`
- Change the title or closing slide, also in the example deck: `templates/latex/presentation/skeleton.tex`

## Parent

- [`templates/latex/`](../latex.md)

## Contents

| Name                                                                         | Description |
| ---------------------------------------------------------------------------- | --- |
| [`primitives/`](presentation/primitives.md)                                  | Library of ready-made example slides for LaTeX presentations, grouped by what a slide has to show. |
| [`STYLE.md`](presentation/STYLE.md.md)                                       | Guide for building slides in the presentation theme: which slide pattern to use when, and the design rules. |
| [`beamerthemepresentation.sty`](presentation/beamerthemepresentation.sty.md) | The polished slide theme: colours, fonts, agenda and chapter slides, and the macros every slide pattern uses. |
| [`example.tex`](presentation/example.tex.md)                                 | Generated example deck that shows every slide pattern of the presentation theme once. |
| [`skeleton.tex`](presentation/skeleton.tex.md)                               | Starting document of a new polished slide deck: title, agenda, two placeholder chapters and a closing sentence. |
| [`template.toml`](presentation/template.toml.md)                             | Registers the presentation template: its name, theme file, image macro and the groups of slide patterns. |
