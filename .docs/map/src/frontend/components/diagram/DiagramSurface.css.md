# `src/frontend/components/diagram/DiagramSurface.css`

Maps React Flow's colours to the app's theme and thickens strokes when zoomed out.

Consumes:
- The app's theme colour variables and the surface's detail level attribute

Provides:
- The `--diagram-stroke-scale` that cards and lines read

Facts:
- `touch-action: none` is set on the whole surface because React Flow sets it on its background only

## Directory

- [`src/frontend/components/diagram/`](../diagram.md)

## Imported by

- [`src/frontend/components/diagram/DiagramSurface.tsx`](DiagramSurface.tsx.md)
