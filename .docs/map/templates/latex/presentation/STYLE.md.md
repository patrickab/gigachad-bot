# `templates/latex/presentation/STYLE.md`

Guide for building slides in the presentation theme: which slide pattern to use when, and the design rules.

The LaTeX chat agent reads this first when a deck uses the presentation theme. It keeps decks consistent by having every slide start from a ready pattern, called a primitive, instead of custom markup.

Consumes:
- The macros of the theme and the patterns in `primitives/`

Provides:
- A table from what a slide should say to the pattern that fits it
- The naming convention for theme macros, tunable lengths and internals
- Limits per slide type, such as six steps, seven timeline rows or six references

Invariants:
- The table of patterns must match the files in `primitives/`
- The accent colour marks only the single thing in focus, and a deck adds no colours of its own

Facts:
- Rules shared by all themes live in the LaTeX agent's prompt, `templates/workbench/latex.md`; some are repeated here, such as the title as a claim and the source right under what is taken from elsewhere
- Open-question marks from a draft do not exist in this theme and have to be settled before switching

## Directory

- [`templates/latex/presentation/`](../presentation.md)
