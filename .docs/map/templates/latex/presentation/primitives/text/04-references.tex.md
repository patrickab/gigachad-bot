# `templates/latex/presentation/primitives/text/04-references.tex`

Slide pattern: the full reference for every source named on the slides, up to six per slide.

Consumes:
- The theme's references environment

Provides:
- The pattern `text/references`, placed before the closing slide of a deck

Invariants:
- Line 1 is `% <Label>: <purpose>` followed by exactly one frame, else the file is skipped

Facts:
- It is the only pattern without speaker notes
- Entries are typed by hand: nothing links them to the short sources on the slides or to a bibliography file
- The build script opens the subsection "Sources" at this id: renaming the file, other than its number, stops the build

## Directory

- [`templates/latex/presentation/primitives/text/`](../text.md)
