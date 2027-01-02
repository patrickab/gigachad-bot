# `src/frontend/hooks/useTwoFingerGesture.ts`

React hook that follows a two-finger pinch and pan of a surface, for the canvas, diagrams, plots and PDF viewer.

It ties the listener of `lib/twoFingerGesture.ts` to a React element, which hands the caller a zoom ratio and the start and current centre of two touches. The caller moves its own camera from a snapshot taken when the second finger landed.

Consumes:
- `lib/twoFingerGesture.ts`, which does the touch handling and palm rejection without React, so that the repo map's own page can load it too

Provides:
- The gesture is followed while the surface is mounted and `enabled` is not false
- Callbacks changed by a re-render, also during a gesture, are the ones called: the listener is not re-attached for them

Facts:
- The effect does nothing when the ref holds no element as it runs, and runs again only when the ref object or `enabled` changes

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imports

- [`src/frontend/lib/twoFingerGesture.ts`](../lib/twoFingerGesture.ts.md)

## Imported by

- [`src/frontend/components/content/PlotElement.tsx`](../components/content/PlotElement.tsx.md)
- [`src/frontend/components/content/pdf/usePdfZoom.ts`](../components/content/pdf/usePdfZoom.ts.md)
- [`src/frontend/features/mobile/canvas/useTouchCamera.ts`](../features/mobile/canvas/useTouchCamera.ts.md)
- [`src/frontend/hooks/useCameraGestures.ts`](useCameraGestures.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useTwoFingerGesture`](#interface-useTwoFingerGesture) | function | ×4 | ×4 | `listenToTwoFingerGesture` while the surface is mounted and enabled. The callbacks may change during a gesture. | `src/frontend/hooks/useTwoFingerGesture.ts:6-20` |

<a id="interface-useTwoFingerGesture"></a>

**`useTwoFingerGesture`** · `src/frontend/hooks/useTwoFingerGesture.ts:6-20` · function · ×4 files · ×4 uses

```ts
export function useTwoFingerGesture<S>(ref: RefObject<HTMLElement | null>, options: TwoFingerGesture<S> & { enabled?: boolean })
```

`listenToTwoFingerGesture` while the surface is mounted and enabled. The callbacks may change during a gesture.
