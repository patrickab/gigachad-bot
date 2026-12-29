# `templates/latex/presentation/STYLE.md`

Guide to the presentation slide theme: which ready-made slide fits what, and how to use its macros.

It keeps decks consistent by having every slide start from a primitive, a ready-made frame, instead of custom markup. It explains only the theme; how to write slides is left to the `gigachad-latex` skill.

Consumes:
- The theme's macros and the frames in `primitives/`, copied from `example.tex` or the primitive file

Provides:
- A table from what a slide should say to the primitive that fits it
- Slide rules and limits: one `\hl` per slide, up to six steps, seven timeline rows and six references per slide
- The theme's colour levels, its naming convention for macros, and the tunable lengths and fonts

Invariants:
- The table of primitives must match the files in `primitives/`
- A deck adds no colours, and the accent marks only the one thing in focus

Facts:
- `\question` of the draft theme is not defined here, so open points are settled before switching; `\visual` becomes a fitting primitive
- Macros starting with `\gc@` are internal and not used in frames

## Directory

- [`templates/latex/presentation/`](../presentation.md)
