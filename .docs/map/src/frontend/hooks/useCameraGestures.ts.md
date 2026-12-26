# `src/frontend/hooks/useCameraGestures.ts`

How a hand moves the camera of a pannable, zoomable surface: the drawing canvas and the diagrams in messages.

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imports

- [`src/frontend/hooks/useTwoFingerGesture.ts`](useTwoFingerGesture.ts.md)
- [`src/frontend/hooks/useWheelGestures.ts`](useWheelGestures.ts.md)
- [`src/frontend/lib/domain/edgeRouting.ts`](../lib/domain/edgeRouting.ts.md)
- [`src/frontend/lib/domain/viewport.ts`](../lib/domain/viewport.ts.md)

## Imported by

- [`src/frontend/components/diagram/PictureFrame.tsx`](../components/diagram/PictureFrame.tsx.md)
- [`src/frontend/features/editor/canvas/camera/useCanvasCamera.ts`](../features/editor/canvas/camera/useCanvasCamera.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useCameraGestures`](#interface-useCameraGestures) | function | ×2 | ×2 |  | `src/frontend/hooks/useCameraGestures.ts:35-157` |
| [`prefersReducedMotion`](#interface-prefersReducedMotion) | constant | ×1 | ×1 |  | `src/frontend/hooks/useCameraGestures.ts:20` |

<a id="interface-useCameraGestures"></a>

**`useCameraGestures`** · `src/frontend/hooks/useCameraGestures.ts:35-157` · function · ×2 files · ×2 uses

```ts
export function useCameraGestures(boxRef: RefObject<HTMLElement | null>, options: CameraGestureOptions)
```

<a id="interface-prefersReducedMotion"></a>

**`prefersReducedMotion`** · `src/frontend/hooks/useCameraGestures.ts:20` · constant · ×1 files · ×1 uses

```ts
export const prefersReducedMotion
```
