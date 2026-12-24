# `src/frontend/features/editor/canvas/camera`

?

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
