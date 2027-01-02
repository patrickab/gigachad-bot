# `src/frontend/hooks/useCameraGestures.ts`

Turns wheel, trackpad, touch and drag input into pan and zoom of a zoomable surface, with smooth motion.

The host keeps the camera and offers reading, moving and clamping it. Wheel, two fingers and the find bar's hits are handled here; a drag is fed in by the host.

Consumes:
- The host's camera callbacks
- The wheel and two-finger gesture hooks
- The find bar's camera reveal event, which it takes by cancelling it

Provides:
- Drag start, move and end, with coasting after a flick
- Stopping motion, and rescaling a running glide when the host scales its camera
- A host without a camera yet can switch wheel, two-finger and reveal handling off
- A host is told before a wheel or two-finger gesture, or a reveal of a hit out of view, moves the camera

Invariants:
- A new gesture ends a running glide or coast
- With reduced motion, zooms and reveals apply at once and nothing coasts

State:
- Running motion and drag samples in refs

Facts:
- Steps of one wheel spin add up on a zoom target the camera glides to, its first step applied with the event

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imports

- [`src/frontend/hooks/useEventListener.ts`](useEventListener.ts.md)
- [`src/frontend/hooks/useTwoFingerGesture.ts`](useTwoFingerGesture.ts.md)
- [`src/frontend/hooks/useWheelGestures.ts`](useWheelGestures.ts.md)
- [`src/frontend/lib/domain/edgeRouting.ts`](../lib/domain/edgeRouting.ts.md)
- [`src/frontend/lib/domain/viewport.ts`](../lib/domain/viewport.ts.md)
- [`src/frontend/lib/findInPage.ts`](../lib/findInPage.ts.md)
- [`src/frontend/lib/utils.ts`](../lib/utils.ts.md)

## Imported by

- [`src/frontend/components/diagram/PictureFrame.tsx`](../components/diagram/PictureFrame.tsx.md)
- [`src/frontend/components/diagram/useSurfaceCamera.ts`](../components/diagram/useSurfaceCamera.ts.md)
- [`src/frontend/features/editor/canvas/camera/useCanvasCamera.ts`](../features/editor/canvas/camera/useCanvasCamera.ts.md)
- [`src/frontend/features/settings/NetworkMap.tsx`](../features/settings/NetworkMap.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useCameraGestures`](#interface-useCameraGestures) | function | ×4 | ×4 | Zooms glide to their target and a flicked drag coasts to a stop, both at once with reduced motion; a new gesture ends… | `src/frontend/hooks/useCameraGestures.ts:39-189` |

<a id="interface-useCameraGestures"></a>

**`useCameraGestures`** · `src/frontend/hooks/useCameraGestures.ts:39-189` · function · ×4 files · ×4 uses

```ts
export function useCameraGestures(boxRef: RefObject<HTMLElement | null>, options: CameraGestureOptions)
```

Zooms glide to their target and a flicked drag coasts to a stop, both at once with reduced motion; a new gesture ends either.
