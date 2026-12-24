# `templates/latex/presentation/primitives/numbers/02-keyfigures.tex`

Slide pattern: two or three key numbers side by side, optionally with a bar against a reference.

Consumes:
- The theme's key-figures environment

Provides:
- The pattern `numbers/keyfigures`

Invariants:
- The count given to the environment must equal the number of figures, since it sets their width
- The optional fraction draws the bar and is separate from the printed value: both have to be changed together
- Line 1 is `% <Label>: <purpose>` followed by exactly one frame, else the file is skipped

## Directory

- [`templates/latex/presentation/primitives/numbers/`](../numbers.md)
