# `src/frontend/features/editor/architecture/ArchitectureEdge.css`

Styles the handle that bends a selected connection in the architecture diagram.

Consumes:
- The `--line-zoom` variable set by DiagramLine

Provides:
- A grab area that keeps its size on the screen at every zoom, larger for coarse pointers

Facts:
- The visible knob keeps its screen size only when zoomed out, like the grips of a card

## Directory

- [`src/frontend/features/editor/architecture/`](../architecture.md)

## Imported by

- [`src/frontend/features/editor/architecture/ArchitectureEdge.tsx`](ArchitectureEdge.tsx.md)
