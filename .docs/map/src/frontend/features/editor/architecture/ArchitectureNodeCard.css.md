# `src/frontend/features/editor/architecture/ArchitectureNodeCard.css`

Styles an architecture diagram card's text, connection handles, resize grips and remove button.

Consumes:
- Size variables and `data-*` states set by ArchitectureNodeCard.tsx
- React Flow's handle and resize-control class names

Provides:
- Zoomed out, a card shows only its larger title
- Title text cut to whole lines with an ellipsis

Invariants:
- Selectors outweigh React Flow's stylesheet, whichever loads first
- Handles are hidden, not removed, because React Flow anchors connections to them

Facts:
- The `!important` z-index lifts a card with an open kind list, since React Flow sets z-index inline
- While the text is measured, it shows in full regardless of zoom

## Directory

- [`src/frontend/features/editor/architecture/`](../architecture.md)

## Imported by

- [`src/frontend/features/editor/architecture/ArchitectureNodeCard.tsx`](ArchitectureNodeCard.tsx.md)
