# `src/frontend/features/editor/canvas/camera/useCanvasCamera.ts`

Pan and zoom of one canvas by wheel, touch and drag, and conversion between screen and canvas points.

The camera is local to the device and is not written back to the document. Everything on the canvas positions itself through the zoom and offset it returns.

Consumes:
- A viewport saved in older documents, used once as the starting view
- The zoom of the hosting canvas, for nested canvases

Provides:
- Current zoom and offset, both as state for rendering and as refs for event handlers
- A settled zoom that follows 250 ms after the last change, for content that is expensive to redraw
- Screen to canvas conversion and the placement that centers new content

Invariants:
- All camera writes go through one setter that keeps refs and state in step
- The returned zoom includes the host's zoom; limits of 0.15 to 3 apply to the canvas's own part
- The restore of the starting view must run before the resize handling is set up, which records the frame it used
- A pan or two-finger gesture stops a glide or coast still running; a wheel step stops a coast and extends a running zoom glide

State:
- Zoom, offset and the running motion live in the component and are lost on unmount

Facts:
- Wheel and pinch over one of the canvas's own attachment windows are left to that window
- Nested canvases zoom around their center, a top-level one around the cursor
- The wheel listener is attached natively and non-passive so that it can prevent the page from scrolling
- Wheel glide and pan coasting are skipped when the user prefers reduced motion
- A comment lists the middle mouse button for panning, but the container's pointer handling sends that button to the tool gestures

## Directory

- [`src/frontend/features/editor/canvas/camera/`](../camera.md)

## Imports

- [`src/frontend/features/editor/canvas/attachments/canvasTransfer.ts`](../attachments/canvasTransfer.ts.md)
- [`src/frontend/hooks/useDebouncedValue.ts`](../../../../hooks/useDebouncedValue.ts.md)
- [`src/frontend/hooks/useTwoFingerGesture.ts`](../../../../hooks/useTwoFingerGesture.ts.md)
- [`src/frontend/hooks/useViewportReframe.ts`](../../../../hooks/useViewportReframe.ts.md)
- [`src/frontend/lib/domain/edgeRouting.ts`](../../../../lib/domain/edgeRouting.ts.md)
- [`src/frontend/lib/domain/viewport.ts`](../../../../lib/domain/viewport.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../CanvasEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useCanvasCamera`](#interface-useCanvasCamera) | function | ×1 | ×1 | Pan/zoom state of one canvas. `scale` is the effective on-screen scale: the canvas's own zoom times its host's. Every… | `src/frontend/features/editor/canvas/camera/useCanvasCamera.ts:39-225` |

<a id="interface-useCanvasCamera"></a>

**`useCanvasCamera`** · `src/frontend/features/editor/canvas/camera/useCanvasCamera.ts:39-225` · function · ×1 files · ×1 uses

```ts
export function useCanvasCamera(containerRef: RefObject<HTMLDivElement | null>, { viewport, hostScale, depth }: CanvasCameraOptions)
```

Pan/zoom state of one canvas. `scale` is the effective on-screen scale: the canvas's own zoom
times its host's. Every camera write goes through one setter that keeps refs and state in step.

- A wheel zoom glides to its target and a flicked pan coasts to a stop, both instant with reduced motion
- Any new gesture takes over from a glide or coast still running
