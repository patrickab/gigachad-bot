# `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts`

Lets selected ink be dragged from one canvas into another, such as into or out of a nested canvas window.

Each mounted canvas registers its surface here, so the one being dragged from can find the one under the pointer without knowing it. It also answers which canvas owns an event that landed in an attachment window.

Provides:
- The innermost canvas under a point, or none when that is the one the drag started in
- Conversion of strokes between two canvases that keeps their position and size on screen
- The check that keeps a canvas from zooming when the pointer is in one of its own windows

Invariants:
- The search for a drop target ends at the canvas the drag started in: going on would hand a move inside a nested canvas to its host
- The conversion scales the stroke width by the zoom ratio, unlike a lasso resize, which leaves it alone
- The ownership check tests containment: a nested canvas also lies inside a window, its host's, and must still zoom itself

State:
- A module-level map from mounted canvas elements to their drop handlers; each canvas unregisters on unmount

Facts:
- The ownership check exists because native listeners run before React's event dispatch, so stopping propagation in JSX comes too late

## Directory

- [`src/frontend/features/editor/canvas/attachments/`](../attachments.md)

## Imports

- [`src/frontend/lib/domain/edgeRouting.ts`](../../../../lib/domain/edgeRouting.ts.md)
- [`src/frontend/lib/drawing.ts`](../../../../lib/drawing.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/camera/useCanvasCamera.ts`](../camera/useCanvasCamera.ts.md)
- [`src/frontend/features/editor/canvas/selection/useCanvasSelection.ts`](../selection/useCanvasSelection.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`StrokeDrop`](#interface-StrokeDrop) | type | ×1 | ×1 |  | `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:15` |
| [`dropTargetAt`](#interface-dropTargetAt) | function | ×1 | ×1 | Innermost registered surface under the point, null when that is the one being dragged from. Walking up from the topmost… | `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:45-53` |
| [`inOwnAttachment`](#interface-inOwnAttachment) | function | ×1 | ×2 | True when an event landed in an attachment window that *this* surface owns — those (PDFs, nested canvases) handle their… | `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:60-63` |
| [`registerDropTarget`](#interface-registerDropTarget) | function | ×1 | ×1 | Register `el` as a drop surface; returns the unregister function. | `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:19-22` |
| [`remapAcrossCanvases`](#interface-remapAcrossCanvases) | function | ×1 | ×1 | Rewrite a stroke from one canvas's units into another's, going through client px, so it keeps both its position and its… | `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:28-38` |
| [`CanvasSurface`](#interface-CanvasSurface) | interface | ×0 | ×0 | A canvas surface as the transfer sees it: where it sits on screen, and how it maps its own units onto that. `rect` only… | `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:14` |

<a id="interface-StrokeDrop"></a>

**`StrokeDrop`** · `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:15` · type · ×1 files · ×1 uses

```ts
export type StrokeDrop
```

<a id="interface-dropTargetAt"></a>

**`dropTargetAt`** · `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:45-53` · function · ×1 files · ×1 uses

```ts
export function dropTargetAt(x: number, y: number, self: HTMLElement | null): StrokeDrop | null
```

Innermost registered surface under the point, null when that is the one being dragged from.
Walking up from the topmost element picks a nested window over its host. The walk ends at `self`:
going on would hand a move inside a nested canvas to its host.

<a id="interface-inOwnAttachment"></a>

**`inOwnAttachment`** · `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:60-63` · function · ×1 files · ×2 uses

```ts
export function inOwnAttachment(target: EventTarget | null, el: HTMLElement): boolean
```

True when an event landed in an attachment window that *this* surface owns — those
(PDFs, nested canvases) handle their own scroll and zoom, so the host must keep its
hands off. Containment is the whole point: a nested canvas's own container also sits
inside an attachment element, its own, and that one must still zoom itself. Native
listeners run before React's synthetic dispatch, so a JSX stopPropagation can't do it.

<a id="interface-registerDropTarget"></a>

**`registerDropTarget`** · `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:19-22` · function · ×1 files · ×1 uses

```ts
export function registerDropTarget(el: HTMLElement, drop: StrokeDrop): () => void
```

Register `el` as a drop surface; returns the unregister function.

<a id="interface-remapAcrossCanvases"></a>

**`remapAcrossCanvases`** · `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:28-38` · function · ×1 files · ×1 uses

```ts
export function remapAcrossCanvases(stroke: StrokeData, from: CanvasSurface, to: CanvasSurface): StrokeData
```

Rewrite a stroke from one canvas's units into another's, going through client px, so
it keeps both its position and its size on screen. `width` is in canvas units, so it
takes the zoom ratio too — dropping into a canvas zoomed out 2× would otherwise double
the apparent pen thickness.

<a id="interface-CanvasSurface"></a>

**`CanvasSurface`** · `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:14` · interface · ×0 files · ×0 uses

```ts
export interface CanvasSurface
```

A canvas surface as the transfer sees it: where it sits on screen, and how it maps its own units onto that. `rect` only needs left/top, so tests can pass a bare object.
