# `src/frontend/lib/repo-map/canvas.ts`

The map canvas: draws the repository as nested circles that open while zooming in, with the legend, which filters by…

## Directory

- [`src/frontend/lib/repo-map/`](../repo-map.md)

## Imports

- [`src/frontend/lib/repo-map/canvas-lib.ts`](canvas-lib.ts.md)
- [`src/frontend/lib/repo-map/dom.ts`](dom.ts.md)
- [`src/frontend/lib/repo-map/nodes.ts`](nodes.ts.md)
- [`src/frontend/lib/repo-map/types.ts`](types.ts.md)
- [`src/frontend/lib/twoFingerGesture.ts`](../twoFingerGesture.ts.md)
- [`src/frontend/lib/wheelGestures.ts`](../wheelGestures.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/visualize/client.ts`](../../../../packages/memory-store/ts/repo_map/visualize/client.ts.md)
- [`src/frontend/features/pi/repo-map/RepoCanvas.tsx`](../../features/pi/repo-map/RepoCanvas.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`mountCanvas`](#interface-mountCanvas) | function | ×2 | ×2 | Draws the map into `region`, which needs a position. Returns what removes it again. | `src/frontend/lib/repo-map/canvas.ts:170-1093` |
| [`CanvasHost`](#interface-CanvasHost) | interface | ×0 | ×0 | What the canvas needs of the page around it. | `src/frontend/lib/repo-map/canvas.ts:157-162` |
| [`CanvasOptions`](#interface-CanvasOptions) | interface | ×0 | ×0 |  | `src/frontend/lib/repo-map/canvas.ts:164-167` |

<a id="interface-mountCanvas"></a>

**`mountCanvas`** · `src/frontend/lib/repo-map/canvas.ts:170-1093` · function · ×2 files · ×2 uses

```ts
export function mountCanvas(region: HTMLElement, app: CanvasHost, { hasFitKey = false }: CanvasOptions = {}): () => void
```

Draws the map into `region`, which needs a position. Returns what removes it again.

<a id="interface-CanvasHost"></a>

**`CanvasHost`** · `src/frontend/lib/repo-map/canvas.ts:157-162` · interface · ×0 files · ×0 uses

```ts
export interface CanvasHost
```

What the canvas needs of the page around it.

<a id="interface-CanvasOptions"></a>

**`CanvasOptions`** · `src/frontend/lib/repo-map/canvas.ts:164-167` · interface · ×0 files · ×0 uses

```ts
export interface CanvasOptions
```
