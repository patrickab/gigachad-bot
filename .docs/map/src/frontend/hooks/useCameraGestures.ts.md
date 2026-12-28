# `src/frontend/hooks/useCameraGestures.ts`

How a hand moves the camera of a surface that pans and zooms. Wheel, trackpad, two fingers and the find bar's hits are…

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imports

- [`src/frontend/hooks/useEventListener.ts`](useEventListener.ts.md)
- [`src/frontend/hooks/useTwoFingerGesture.ts`](useTwoFingerGesture.ts.md)
- [`src/frontend/hooks/useWheelGestures.ts`](useWheelGestures.ts.md)
- [`src/frontend/lib/domain/edgeRouting.ts`](../lib/domain/edgeRouting.ts.md)
- [`src/frontend/lib/domain/viewport.ts`](../lib/domain/viewport.ts.md)
- [`src/frontend/lib/findInPage.ts`](../lib/findInPage.ts.md)

## Imported by

- [`src/frontend/components/diagram/PictureFrame.tsx`](../components/diagram/PictureFrame.tsx.md)
- [`src/frontend/features/editor/canvas/camera/useCanvasCamera.ts`](../features/editor/canvas/camera/useCanvasCamera.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useCameraGestures`](#interface-useCameraGestures) | function | ×2 | ×2 | Zooms glide to their target and a flicked drag coasts to a stop, both at once with reduced motion; a new gesture ends… | `src/frontend/hooks/useCameraGestures.ts:36-180` |
| [`prefersReducedMotion`](#interface-prefersReducedMotion) | constant | ×1 | ×1 |  | `src/frontend/hooks/useCameraGestures.ts:20` |

<a id="interface-useCameraGestures"></a>

**`useCameraGestures`** · `src/frontend/hooks/useCameraGestures.ts:36-180` · function · ×2 files · ×2 uses

```ts
export function useCameraGestures(boxRef: RefObject<HTMLElement | null>, options: CameraGestureOptions)
```

Zooms glide to their target and a flicked drag coasts to a stop, both at once with reduced motion; a new gesture ends either.

<a id="interface-prefersReducedMotion"></a>

**`prefersReducedMotion`** · `src/frontend/hooks/useCameraGestures.ts:20` · constant · ×1 files · ×1 uses

```ts
export const prefersReducedMotion
```
