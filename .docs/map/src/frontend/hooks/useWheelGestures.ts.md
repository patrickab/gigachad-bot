# `src/frontend/hooks/useWheelGestures.ts`

The wheel of every surface that pans and zooms: diagrams and the drawing canvas.

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imports

- [`src/frontend/lib/domain/edgeRouting.ts`](../lib/domain/edgeRouting.ts.md)
- [`src/frontend/lib/platform/desktop.ts`](../lib/platform/desktop.ts.md)

## Imported by

- [`src/frontend/components/diagram/useSurfaceCamera.ts`](../components/diagram/useSurfaceCamera.ts.md)
- [`src/frontend/features/editor/canvas/camera/useCanvasCamera.ts`](../features/editor/canvas/camera/useCanvasCamera.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useWheelGestures`](#interface-useWheelGestures) | function | ×2 | ×2 | Pans with a trackpad's two fingers, zooms at the pointer with its pinch, ctrl+wheel or a mouse wheel. The callbacks… | `src/frontend/hooks/useWheelGestures.ts:41-81` |

<a id="interface-useWheelGestures"></a>

**`useWheelGestures`** · `src/frontend/hooks/useWheelGestures.ts:41-81` · function · ×2 files · ×2 uses

```ts
export function useWheelGestures(boxRef: RefObject<HTMLElement | null>, { isEnabled = true, ignoreTarget, onPan, onZoom }: {
  isEnabled?: boolean
  /** A wheel over a target for which this returns true belongs to something nested and is left alone. */
  ignoreTarget?: (target: Element) => boolean
  onPan: (delta: Point) => void
  onZoom: (factor: number, anchor: Point) => void
})
```

Pans with a trackpad's two fingers, zooms at the pointer with its pinch, ctrl+wheel or a mouse wheel. The callbacks must be stable: a new one starts a new gesture.
