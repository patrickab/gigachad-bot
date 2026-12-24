# `templates/latex/draft`

LaTeX template for drafting a talk: plain slides that settle the content before any design work.

It separates deciding what a talk says from making it look good. Planned visuals and open questions stay visible as marked placeholders instead of being filled with guesses.

A new draft deck starts from the skeleton and gets its own copy of the theme file. The LaTeX chat agent reads the style guide while the deck uses this theme. Once the story is settled, the deck switches its theme line to the presentation template and keeps its title, agenda and sections. Placeholders for visuals and questions must be gone by then: the presentation theme does not know them, and the deck would fail to build.

## Boundaries

- Title, agenda and sections of a draft must also work in the presentation theme, since a deck moves there unchanged

## Where to change

- Change how the agent works with the user on a draft: `templates/latex/draft/STYLE.md`
- Change the placeholders for planned visuals and open questions: `templates/latex/draft/STYLE.md`, `templates/latex/draft/beamerthemedraft.sty`, `templates/latex/draft/skeleton.tex`

## Parent

- [`templates/latex/`](../latex.md)

## Contents

| Name                                                    | Description |
| ------------------------------------------------------- | --- |
| [`STYLE.md`](draft/STYLE.md.md)                         | Guide for the agent while a slide deck is a draft: settle the story with the user, leave layout alone. |
| [`beamerthemedraft.sty`](draft/beamerthemedraft.sty.md) | Plain slide theme for drafting a talk, with placeholders for planned visuals and open questions. |
| [`skeleton.tex`](draft/skeleton.tex.md)                 | Starting document of a new draft slide deck: title, agenda, two chapters and a closing line. |
| [`template.toml`](draft/template.toml.md)               | Registers the draft slide deck as a template: its name in the app and the theme file a new deck gets. |
