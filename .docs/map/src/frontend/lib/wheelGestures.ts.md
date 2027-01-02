# `src/frontend/lib/wheelGestures.ts`

The wheel of every surface that pans and zooms: a mouse wheel zooms, a trackpad pans. Free of React and of path…

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imported by

- [`packages/memory-store/apps/repo-map-explorer/page/shell.ts`](../../../packages/memory-store/apps/repo-map-explorer/page/shell.ts.md)
- [`src/frontend/components/content/PlotElement.tsx`](../components/content/PlotElement.tsx.md)
- [`src/frontend/hooks/useWheelGestures.ts`](../hooks/useWheelGestures.ts.md)
- [`src/frontend/lib/platform/desktop.ts`](platform/desktop.ts.md)
- [`src/frontend/lib/repo-map/canvas.ts`](repo-map/canvas.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`OWN_WHEEL_ATTRIBUTE`](#interface-OWN_WHEEL_ATTRIBUTE) | constant | ×3 | ×3 | Marks an element that zooms itself: Ctrl+wheel and pinches inside it leave the zoom of a desktop app alone. | `src/frontend/lib/wheelGestures.ts:5` |
| [`listenToWheelGestures`](#interface-listenToWheelGestures) | function | ×2 | ×2 | Pans with a trackpad's two fingers, zooms at the pointer with its pinch, ctrl+wheel or a mouse wheel. Returns what ends… | `src/frontend/lib/wheelGestures.ts:46-79` |
| [`WheelGestures`](#interface-WheelGestures) | interface | ×1 | ×1 |  | `src/frontend/lib/wheelGestures.ts:34-43` |

<a id="interface-OWN_WHEEL_ATTRIBUTE"></a>

**`OWN_WHEEL_ATTRIBUTE`** · `src/frontend/lib/wheelGestures.ts:5` · constant · ×3 files · ×3 uses

```ts
export const OWN_WHEEL_ATTRIBUTE
```

Marks an element that zooms itself: Ctrl+wheel and pinches inside it leave the zoom of a desktop app alone.

<a id="interface-listenToWheelGestures"></a>

**`listenToWheelGestures`** · `src/frontend/lib/wheelGestures.ts:46-79` · function · ×2 files · ×2 uses

```ts
export function listenToWheelGestures(box: Element & GlobalEventHandlers, { isZoomOnly = false, ignoreTarget, onPan, onZoom }: WheelGestures): () => void
```

Pans with a trackpad's two fingers, zooms at the pointer with its pinch, ctrl+wheel or a mouse wheel. Returns what ends it.

<a id="interface-WheelGestures"></a>

**`WheelGestures`** · `src/frontend/lib/wheelGestures.ts:34-43` · interface · ×1 files · ×1 uses

```ts
export interface WheelGestures
```
