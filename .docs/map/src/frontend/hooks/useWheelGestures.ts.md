# `src/frontend/hooks/useWheelGestures.ts`

Interprets the wheel over a zoomable surface: a mouse wheel zooms, a trackpad pans.

Consumes:
- The desktop app's attribute that marks an element as handling the wheel itself, so the app does not zoom along

Provides:
- Pan deltas, or a zoom factor at the pointer for pinch, ctrl+wheel or a mouse wheel

Invariants:
- The callbacks have to be stable: a new one re-attaches the listener and starts a new gesture

Facts:
- Mouse or trackpad is guessed at the start of a gesture and kept for it; a free-spinning mouse wheel counts as a trackpad
- The listener is native, as React's wheel listeners are passive and cannot keep the page from zooming
- It listens in the capture phase, so an outer surface sees the wheel first and must pass nested ones by with `ignoreTarget`
- Without ctrl, a scrollable list inside a `nowheel` element keeps the wheel

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imports

- [`src/frontend/lib/domain/edgeRouting.ts`](../lib/domain/edgeRouting.ts.md)
- [`src/frontend/lib/platform/desktop.ts`](../lib/platform/desktop.ts.md)

## Imported by

- [`src/frontend/components/diagram/useSurfaceCamera.ts`](../components/diagram/useSurfaceCamera.ts.md)
- [`src/frontend/hooks/useCameraGestures.ts`](useCameraGestures.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useWheelGestures`](#interface-useWheelGestures) | function | ×2 | ×2 | Pans with a trackpad's two fingers, zooms at the pointer with its pinch, ctrl+wheel or a mouse wheel. The callbacks… | `src/frontend/hooks/useWheelGestures.ts:34-78` |

<a id="interface-useWheelGestures"></a>

**`useWheelGestures`** · `src/frontend/hooks/useWheelGestures.ts:34-78` · function · ×2 files · ×2 uses

```ts
export function useWheelGestures(boxRef: RefObject<HTMLElement | null>, { isEnabled = true, isZoomOnly = false, ignoreTarget, onPan, onZoom }: {
  isEnabled?: boolean
  /** Leaves a wheel without ctrl to the page around the surface. */
  isZoomOnly?: boolean
  /** A wheel over such a target belongs to something nested. */
  ignoreTarget?: (target: Element) => boolean
  onPan: (delta: Point) => void
  onZoom: (factor: number, anchor: Point) => void
})
```

Pans with a trackpad's two fingers, zooms at the pointer with its pinch, ctrl+wheel or a mouse wheel. The callbacks must be stable: a new one starts a new gesture.
