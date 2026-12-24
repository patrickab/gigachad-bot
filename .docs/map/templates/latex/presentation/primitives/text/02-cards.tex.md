# `templates/latex/presentation/primitives/text/02-cards.tex`

Slide pattern: two to four parallel ideas as cards of equal height, each with a few short points.

Consumes:
- The theme's card row and titled card

Provides:
- The pattern `text/cards`

Invariants:
- The number given to the card row is its column count and has to match the number of cards
- Line 1 is `% <Label>: <purpose>` followed by exactly one frame, else the file is skipped

## Directory

- [`templates/latex/presentation/primitives/text/`](../text.md)
