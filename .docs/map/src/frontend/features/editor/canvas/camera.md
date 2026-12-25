# `src/frontend/features/editor/canvas/camera`

Pan and zoom of the drawing canvas, with the dotted background grid that moves along.

Everything on a canvas, except a window shown fullscreen, positions itself through the zoom and offset kept here, and pointer positions are converted to canvas points here. The view belongs to the open canvas on this device: it is lost when the canvas closes and is never written to the document; a view saved in an older document only serves as the starting point. A canvas nested in another one multiplies its own zoom with its host's. Content that is expensive to redraw follows a second, settled zoom that updates shortly after the zoom stops changing. Wheel and pinch over the content of one of the canvas's own attachment windows are left to that window; over its title bar they zoom the canvas.

## Parent

- [`src/frontend/features/editor/canvas/`](../canvas.md)

## Contents

| Name                                                 | Description |
| ---------------------------------------------------- | --- |
| [`CanvasDotGrid.tsx`](camera/CanvasDotGrid.tsx.md)   | The dotted background grid that moves and scales with the canvas. |
| [`useCanvasCamera.ts`](camera/useCanvasCamera.ts.md) | Pan and zoom of one canvas by wheel, touch and drag, and conversion between screen and canvas points. |

## Imports from

- [`src/frontend/features/editor/canvas/attachments/`](attachments.md)
- [`src/frontend/hooks/`](../../../hooks.md)
- [`src/frontend/lib/domain/`](../../../lib/domain.md)

## Imported by

- [`src/frontend/features/editor/canvas/`](../canvas.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CanvasDotGrid`](camera/CanvasDotGrid.tsx.md#interface-CanvasDotGrid) | function | ×1 | ×1 | Keep a quiet, world-anchored grid with eased fades between density levels. | `src/frontend/features/editor/canvas/camera/CanvasDotGrid.tsx:15-40` |
| [`useCanvasCamera`](camera/useCanvasCamera.ts.md#interface-useCanvasCamera) | function | ×1 | ×1 | Pan/zoom state of one canvas. `scale` is the effective on-screen scale: the canvas's own zoom times its host's. Every… | `src/frontend/features/editor/canvas/camera/useCanvasCamera.ts:39-225` |

**`CanvasDotGrid`** · `src/frontend/features/editor/canvas/camera/CanvasDotGrid.tsx:15-40` · function · ×1 files · ×1 uses

```tsx
export function CanvasDotGrid({ offset, scale, active }: { offset: Point; scale: number; active: boolean })
```

Keep a quiet, world-anchored grid with eased fades between density levels.

- Faint at rest, it comes forward while `active` (the canvas is moving or being drawn on), when a reference helps

**`useCanvasCamera`** · `src/frontend/features/editor/canvas/camera/useCanvasCamera.ts:39-225` · function · ×1 files · ×1 uses

```ts
export function useCanvasCamera(containerRef: RefObject<HTMLDivElement | null>, { viewport, hostScale, depth }: CanvasCameraOptions)
```

Pan/zoom state of one canvas. `scale` is the effective on-screen scale: the canvas's own zoom
times its host's. Every camera write goes through one setter that keeps refs and state in step.

- A wheel zoom glides to its target and a flicked pan coasts to a stop, both instant with reduced motion
- Any new gesture takes over from a glide or coast still running
