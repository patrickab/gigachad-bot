# `src/frontend/features/mobile/canvas/useTouchCamera.ts`

Moves the camera of a read-only phone surface by touch: one finger pans, two zoom about their centre. A tap still…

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
