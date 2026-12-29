# `src/frontend/features/mobile/canvas/useTouchCamera.ts`

Pans and zooms the camera of a read-only phone surface by touch, leaving taps to what lies on it.

Consumes:
- A camera the caller keeps, with its setter and a scale clamp; a null camera (surface not fitted yet) makes gestures do nothing
- The shared two-finger gesture for the pinch

Provides:
- Event handlers for the surface: one finger pans, two zoom about their centre
- The click that would end a pan or pinch is swallowed, a plain tap goes through

State:
- The running pan, the fingers down and whether the gesture moved, in refs

Facts:
- The pointer is captured only after 8 px of movement, so that a tap still reaches its target
- A pen or mouse pointer down forgets the touch points, so a palm resting beside the pen does not pan once the pen lifts
- A primary pen or mouse drag pans too
- The finger left on the surface after a pinch goes on panning

## Directory

- [`src/frontend/features/mobile/canvas/`](../canvas.md)

## Imports

- [`src/frontend/hooks/useTwoFingerGesture.ts`](../../../hooks/useTwoFingerGesture.ts.md)
- [`src/frontend/lib/domain/viewport.ts`](../../../lib/domain/viewport.ts.md)

## Imported by

- [`src/frontend/features/mobile/canvas/CanvasViewer.tsx`](CanvasViewer.tsx.md)
- [`src/frontend/features/mobile/files/ArchitectureFileView.tsx`](../files/ArchitectureFileView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useTouchCamera`](#interface-useTouchCamera) | function | ×2 | ×2 | Answers the event handlers of the surface in `surfaceRef`. | `src/frontend/features/mobile/canvas/useTouchCamera.ts:21-79` |

<a id="interface-useTouchCamera"></a>

**`useTouchCamera`** · `src/frontend/features/mobile/canvas/useTouchCamera.ts:21-79` · function · ×2 files · ×2 uses

```ts
export function useTouchCamera(surfaceRef: RefObject<HTMLElement | null>, { camera, setCamera, clampScale }: TouchCameraOptions)
```

Answers the event handlers of the surface in `surfaceRef`.
