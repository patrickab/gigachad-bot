# `templates/latex/presentation/primitives/text/01-bullets.tex`

Slide pattern: a short bullet list of causes and their effects.

Consumes:
- Beamer's plain list, styled by the theme, and the theme's highlight macro

Provides:
- The pattern `text/bullets`

Invariants:
- At most one highlighted phrase per slide
- Line 1 is `% <Label>: <purpose>` followed by exactly one frame, else the file is skipped

Facts:
- The build script opens the subsection "Points" at this id: renaming the file, other than its number, stops the build

## Directory

- [`templates/latex/presentation/primitives/text/`](../text.md)
