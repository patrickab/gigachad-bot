# `src/frontend/features/editor/canvas/camera/useCanvasCamera.ts`

Pan and zoom of one desktop canvas by wheel, pointer drag and touch, and conversion from screen to canvas points.

The camera is local to the device and is not written back to the document. While it moves nothing re-renders: the drawn layers are moved and stretched as finished pictures, and they are laid out anew once the camera rests.

Consumes:
- A viewport saved in the document, used once as the starting view
- The zoom of the hosting canvas, for nested canvases

Provides:
- The zoom and offset of the last layout as state, the camera as shown in refs and in a live camera others can follow
- Screen to canvas conversion and the placement that centers new content

Invariants:
- All camera writes keep the refs and the live camera in step
- A press settles a moving camera before anything below handles it, since a nested canvas measures itself on screen
- The restore of the starting view runs before the resize handling is set up, which records the frame it used

State:
- Laid-out zoom and offset in component state; the shown camera and the running glide or coast in refs; all lost on unmount

Facts:
- Zoom limits of 0.15 to 3 apply to the canvas's own part; the returned scale includes the host's zoom
- The layers are laid out anew during a gesture when stretched beyond half or double, or when the drawn margin no longer covers the view
- A new gesture stops a glide or coast still running; a wheel step stops a coast and extends a running zoom glide
- Wheel and pinch over one of the canvas's own attachment windows are left to that window
- Nested canvases zoom around their center, a top-level one around the cursor
- Wheel glide and pan coasting are skipped when the user prefers reduced motion

## Directory

- [`src/frontend/features/editor/canvas/camera/`](../camera.md)

## Imports

- [`src/frontend/features/editor/canvas/attachments/canvasTransfer.ts`](../attachments/canvasTransfer.ts.md)
- [`src/frontend/features/editor/canvas/camera/liveCamera.ts`](liveCamera.ts.md)
- [`src/frontend/hooks/useTwoFingerGesture.ts`](../../../../hooks/useTwoFingerGesture.ts.md)
- [`src/frontend/hooks/useViewportReframe.ts`](../../../../hooks/useViewportReframe.ts.md)
- [`src/frontend/hooks/useWheelGestures.ts`](../../../../hooks/useWheelGestures.ts.md)
- [`src/frontend/lib/domain/edgeRouting.ts`](../../../../lib/domain/edgeRouting.ts.md)
- [`src/frontend/lib/domain/viewport.ts`](../../../../lib/domain/viewport.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../CanvasEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`INK_MARGIN`](#interface-INK_MARGIN) | constant | ×1 | ×8 | How far the ink is drawn beyond each edge of the view, in screen px at the last layout. | `src/frontend/features/editor/canvas/camera/useCanvasCamera.ts:20` |
| [`useCanvasCamera`](#interface-useCanvasCamera) | function | ×1 | ×1 | Pan/zoom state of one canvas. `scale` is the effective on-screen scale: the canvas's own zoom times its host's. | `src/frontend/features/editor/canvas/camera/useCanvasCamera.ts:49-290` |

<a id="interface-INK_MARGIN"></a>

**`INK_MARGIN`** · `src/frontend/features/editor/canvas/camera/useCanvasCamera.ts:20` · constant · ×1 files · ×8 uses

```ts
export const INK_MARGIN
```

How far the ink is drawn beyond each edge of the view, in screen px at the last layout.

<a id="interface-useCanvasCamera"></a>

**`useCanvasCamera`** · `src/frontend/features/editor/canvas/camera/useCanvasCamera.ts:49-290` · function · ×1 files · ×1 uses

```ts
export function useCanvasCamera(containerRef: RefObject<HTMLDivElement | null>, { viewport, hostScale, depth }: CanvasCameraOptions)
```

Pan/zoom state of one canvas. `scale` is the effective on-screen scale: the canvas's own zoom
times its host's.

- While the camera moves nothing renders: the layers of `inkLayerRef` and `windowLayerRef` are moved and stretched as
  finished pictures. `scale` and `offset` are what they were last laid out for, and follow once the camera has settled
- `scaleRef`, `offsetRef` and `liveCamera` always hold the camera as shown: read those in a gesture
- A press first settles the camera, since a nested canvas measures itself on screen
- A wheel zoom glides to its target and a flicked pan coasts to a stop, both instant with reduced motion
- Any new gesture takes over from a glide or coast still running
