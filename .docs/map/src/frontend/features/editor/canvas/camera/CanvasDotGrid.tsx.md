# `src/frontend/features/editor/canvas/camera/CanvasDotGrid.tsx`

The dotted background grid that moves and scales with the canvas.

Consumes:
- The camera's pan and zoom, and whether the canvas is being moved or drawn on

Provides:
- A visual reference that comes forward during movement and drawing and is faint at rest

Facts:
- Zooming out doubles the dot spacing in steps and fades the dots in between, so the density never jumps
- The pattern covers two grid cells in each direction, because three of its four dots belong to the finer, fading level

## Directory

- [`src/frontend/features/editor/canvas/camera/`](../camera.md)

## Imports

- [`src/frontend/lib/domain/edgeRouting.ts`](../../../../lib/domain/edgeRouting.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../CanvasEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CanvasDotGrid`](#interface-CanvasDotGrid) | function | ×1 | ×1 | Keep a quiet, world-anchored grid with eased fades between density levels. | `src/frontend/features/editor/canvas/camera/CanvasDotGrid.tsx:15-40` |

<a id="interface-CanvasDotGrid"></a>

**`CanvasDotGrid`** · `src/frontend/features/editor/canvas/camera/CanvasDotGrid.tsx:15-40` · function · ×1 files · ×1 uses

```tsx
export function CanvasDotGrid({ offset, scale, active }: { offset: Point; scale: number; active: boolean })
```

Keep a quiet, world-anchored grid with eased fades between density levels.

- Faint at rest, it comes forward while `active` (the canvas is moving or being drawn on), when a reference helps
