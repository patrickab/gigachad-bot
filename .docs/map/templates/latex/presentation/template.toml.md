# `templates/latex/presentation/template.toml`

Registers the presentation template: its name, theme file, image macro and the groups of slide patterns.

Provides:
- The groups and their order, used for the slide picker's headings and the example deck's chapters
- The macro with which a pasted image is inserted into a deck

Invariants:
- Each group key is a folder in `primitives/`; a folder without an entry is sorted last
- The image macro must exist in the theme file

## Directory

- [`templates/latex/presentation/`](../presentation.md)
