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
| [`StrokeDrop`](#interface-StrokeDrop) | type | ×1 | ×1 |  | `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:7` |
| [`dropTargetAt`](#interface-dropTargetAt) | function | ×1 | ×1 | Innermost registered surface under the point, null when that is `self`, the one dragged from. | `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:30-38` |
| [`isInOwnAttachment`](#interface-isInOwnAttachment) | function | ×1 | ×1 | Whether `target` lies in an attachment window on the canvas `el`, not in one that `el` itself lies in. | `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:41-44` |
| [`registerDropTarget`](#interface-registerDropTarget) | function | ×1 | ×1 | Returns the unregister function. | `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:11-14` |
| [`remapAcrossCanvases`](#interface-remapAcrossCanvases) | function | ×1 | ×1 | The stroke in the units of `to`, at the same place and thickness on screen. | `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:17-27` |
| [`CanvasSurface`](#interface-CanvasSurface) | interface | ×0 | ×0 | Where a canvas sits on screen, and its camera. | `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:6` |

<a id="interface-StrokeDrop"></a>

**`StrokeDrop`** · `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:7` · type · ×1 files · ×1 uses

```ts
export type StrokeDrop
```

<a id="interface-dropTargetAt"></a>

**`dropTargetAt`** · `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:30-38` · function · ×1 files · ×1 uses

```ts
export function dropTargetAt(x: number, y: number, self: HTMLElement | null): StrokeDrop | null
```

Innermost registered surface under the point, null when that is `self`, the one dragged from.

<a id="interface-isInOwnAttachment"></a>

**`isInOwnAttachment`** · `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:41-44` · function · ×1 files · ×1 uses

```ts
export function isInOwnAttachment(target: EventTarget | null, el: HTMLElement): boolean
```

Whether `target` lies in an attachment window on the canvas `el`, not in one that `el` itself lies in.

<a id="interface-registerDropTarget"></a>

**`registerDropTarget`** · `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:11-14` · function · ×1 files · ×1 uses

```ts
export function registerDropTarget(el: HTMLElement, drop: StrokeDrop): () => void
```

Returns the unregister function.

<a id="interface-remapAcrossCanvases"></a>

**`remapAcrossCanvases`** · `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:17-27` · function · ×1 files · ×1 uses

```ts
export function remapAcrossCanvases(stroke: StrokeData, from: CanvasSurface, to: CanvasSurface): StrokeData
```

The stroke in the units of `to`, at the same place and thickness on screen.

<a id="interface-CanvasSurface"></a>

**`CanvasSurface`** · `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:6` · interface · ×0 files · ×0 uses

```ts
export interface CanvasSurface
```

Where a canvas sits on screen, and its camera.
