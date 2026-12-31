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

- [`src/frontend/lib/domain/canvasDocument.ts`](../../../../lib/domain/canvasDocument.ts.md)
- [`src/frontend/lib/domain/edgeRouting.ts`](../../../../lib/domain/edgeRouting.ts.md)
- [`src/frontend/lib/drawing.ts`](../../../../lib/drawing.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../CanvasEditor.tsx.md)
- [`src/frontend/features/editor/canvas/camera/useCanvasCamera.ts`](../camera/useCanvasCamera.ts.md)
- [`src/frontend/features/editor/canvas/selection/useCanvasSelection.ts`](../selection/useCanvasSelection.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`isInOwnAttachment`](#interface-isInOwnAttachment) | function | ×2 | ×2 | Whether `target` lies in an attachment window on the canvas `el`, not in one that `el` itself lies in. | `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:45-48` |
| [`DrawingDrop`](#interface-DrawingDrop) | type | ×1 | ×1 |  | `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:8` |
| [`dropTargetAt`](#interface-dropTargetAt) | function | ×1 | ×1 | Innermost registered surface under the point, null when that is `self`, the one dragged from. | `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:34-42` |
| [`registerDropTarget`](#interface-registerDropTarget) | function | ×1 | ×1 | Returns the unregister function. | `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:12-15` |
| [`remapAcrossCanvases`](#interface-remapAcrossCanvases) | function | ×1 | ×1 | The drawing in the units of `to`, at the same place and size on screen. | `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:18-31` |
| [`CanvasSurface`](#interface-CanvasSurface) | interface | ×0 | ×0 | Where a canvas sits on screen, and its camera. | `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:7` |

<a id="interface-isInOwnAttachment"></a>

**`isInOwnAttachment`** · `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:45-48` · function · ×2 files · ×2 uses

```ts
export function isInOwnAttachment(target: EventTarget | null, el: HTMLElement): boolean
```

Whether `target` lies in an attachment window on the canvas `el`, not in one that `el` itself lies in.

<a id="interface-DrawingDrop"></a>

**`DrawingDrop`** · `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:8` · type · ×1 files · ×1 uses

```ts
export type DrawingDrop
```

<a id="interface-dropTargetAt"></a>

**`dropTargetAt`** · `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:34-42` · function · ×1 files · ×1 uses

```ts
export function dropTargetAt(x: number, y: number, self: HTMLElement | null): DrawingDrop | null
```

Innermost registered surface under the point, null when that is `self`, the one dragged from.

<a id="interface-registerDropTarget"></a>

**`registerDropTarget`** · `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:12-15` · function · ×1 files · ×1 uses

```ts
export function registerDropTarget(el: HTMLElement, drop: DrawingDrop): () => void
```

Returns the unregister function.

<a id="interface-remapAcrossCanvases"></a>

**`remapAcrossCanvases`** · `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:18-31` · function · ×1 files · ×1 uses

```ts
export function remapAcrossCanvases({ strokes, shapes, connections }: CanvasDrawing, from: CanvasSurface, to: CanvasSurface): CanvasDrawing
```

The drawing in the units of `to`, at the same place and size on screen.

<a id="interface-CanvasSurface"></a>

**`CanvasSurface`** · `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:7` · interface · ×0 files · ×0 uses

```ts
export interface CanvasSurface
```

Where a canvas sits on screen, and its camera.
