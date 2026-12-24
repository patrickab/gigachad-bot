# `templates/latex/presentation/primitives/text/03-statement.tex`

Slide pattern: one large sentence alone on the slide, for a thesis or a quote.

Consumes:
- The theme's statement macro, whose source line is optional

Provides:
- The pattern `text/statement`, also usable to close a chapter

Invariants:
- The frame stays `[plain,c]`, without title and footer
- Line 1 is `% <Label>: <purpose>` followed by exactly one frame, else the file is skipped

Facts:
- The build script opens the subsection "Theses" at this id: renaming the file, other than its number, stops the build

## Directory

- [`templates/latex/presentation/primitives/text/`](../text.md)
