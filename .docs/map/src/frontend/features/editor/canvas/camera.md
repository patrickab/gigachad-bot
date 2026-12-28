# `src/frontend/features/editor/canvas/camera`

Pan and zoom of the drawing canvas, with the dotted background grid that moves along.

Everything on a canvas, except a window shown fullscreen, is placed through the zoom and offset kept here, and pointer positions are converted to canvas points here. The view belongs to the open canvas on this device: it is lost when the canvas closes and is never written to the document; a view saved in an older document only serves as the starting point. While the view moves, `useCanvasCamera.ts` moves and stretches the drawn ink and windows as finished pictures, and lays them out anew once it has settled, or sooner when they were stretched too far or the drawn ink no longer covers the view; `liveCamera.ts` tells the few parts that follow every frame, such as the grid, where the view is. A canvas nested in another one multiplies its own zoom with its host's. Wheel and pinch over the content of one of the canvas's own attachment windows are left to that window; over its title bar they zoom the canvas.

## Parent

- [`src/frontend/features/editor/canvas/`](../canvas.md)

## Contents

| Name                                                 | Description |
| ---------------------------------------------------- | --- |
| [`CanvasDotGrid.tsx`](camera/CanvasDotGrid.tsx.md)   | The dotted background grid that moves and scales with the canvas. |
| [`liveCamera.ts`](camera/liveCamera.ts.md)           | The camera as shown in this frame, outside React state: only the few parts that follow every frame subscribe to it. |
| [`useCanvasCamera.ts`](camera/useCanvasCamera.ts.md) | Pan and zoom of one desktop canvas by wheel, pointer drag and touch, and conversion from screen to canvas points. |

## Imports from

- [`src/frontend/features/editor/canvas/attachments/`](attachments.md)
- [`src/frontend/hooks/`](../../../hooks.md)
- [`src/frontend/lib/domain/`](../../../lib/domain.md)

## Imported by

- [`src/frontend/features/editor/canvas/`](../canvas.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CanvasDotGrid`](camera/CanvasDotGrid.tsx.md#interface-CanvasDotGrid) | function | ×1 | ×1 | Keep a quiet, world-anchored grid with eased fades between density levels. | `src/frontend/features/editor/canvas/camera/CanvasDotGrid.tsx:15-41` |
| [`INK_MARGIN`](camera/useCanvasCamera.ts.md#interface-INK_MARGIN) | constant | ×1 | ×8 | How far the ink is drawn beyond each edge of the view, in screen px at the last layout. | `src/frontend/features/editor/canvas/camera/useCanvasCamera.ts:19` |
| [`LiveCamera`](camera/liveCamera.ts.md#interface-LiveCamera) | interface | ×1 | ×2 |  | `src/frontend/features/editor/canvas/camera/liveCamera.ts:7-11` |
| [`useCanvasCamera`](camera/useCanvasCamera.ts.md#interface-useCanvasCamera) | function | ×1 | ×1 | Pan/zoom state of one canvas. `scale` is the effective on-screen scale: the canvas's own zoom times its host's. | `src/frontend/features/editor/canvas/camera/useCanvasCamera.ts:40-190` |
| [`useLiveCamera`](camera/liveCamera.ts.md#interface-useLiveCamera) | function | ×1 | ×1 | What `select` picks from the live camera; renders again only when that changes. | `src/frontend/features/editor/canvas/camera/liveCamera.ts:30-33` |

**`CanvasDotGrid`** · `src/frontend/features/editor/canvas/camera/CanvasDotGrid.tsx:15-41` · function · ×1 files · ×1 uses

```tsx
export function CanvasDotGrid({ camera, active }: { camera: LiveCamera; active: boolean })
```

Keep a quiet, world-anchored grid with eased fades between density levels.

- Faint at rest, it comes forward while the canvas moves or is `active` (being drawn on), when a reference helps

**`INK_MARGIN`** · `src/frontend/features/editor/canvas/camera/useCanvasCamera.ts:19` · constant · ×1 files · ×8 uses

```ts
export const INK_MARGIN
```

How far the ink is drawn beyond each edge of the view, in screen px at the last layout.

**`LiveCamera`** · `src/frontend/features/editor/canvas/camera/liveCamera.ts:7-11` · interface · ×1 files · ×2 uses

```ts
export interface LiveCamera
```

**`useCanvasCamera`** · `src/frontend/features/editor/canvas/camera/useCanvasCamera.ts:40-190` · function · ×1 files · ×1 uses

```ts
export function useCanvasCamera(containerRef: RefObject<HTMLDivElement | null>, { viewport, hostScale, depth }: CanvasCameraOptions)
```

Pan/zoom state of one canvas. `scale` is the effective on-screen scale: the canvas's own zoom
times its host's.

- While the camera moves nothing renders: the layers of `inkLayerRef` and `windowLayerRef` are moved and stretched as
  finished pictures. `scale` and `offset` are what they were last laid out for, and follow once the camera has settled
- `scaleRef`, `offsetRef` and `liveCamera` always hold the camera as shown: read those in a gesture
- A press first settles the camera, since a nested canvas measures itself on screen
- Wheel, pinch, glide and coasting are those of `useCameraGestures`

**`useLiveCamera`** · `src/frontend/features/editor/canvas/camera/liveCamera.ts:30-33` · function · ×1 files · ×1 uses

```ts
export function useLiveCamera<T>(camera: LiveCamera, select: (frame: CameraFrame) => T): T
```

What `select` picks from the live camera; renders again only when that changes.
