# `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts`

?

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
| [`StrokeDrop`](#interface-StrokeDrop) | type | ×1 | ×1 |  | `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:13` |
| [`dropTargetAt`](#interface-dropTargetAt) | function | ×1 | ×1 | Innermost registered surface under the point, skipping the one being dragged from — walking up from the topmost element… | `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:39-47` |
| [`inOwnAttachment`](#interface-inOwnAttachment) | function | ×1 | ×2 | True when an event landed in an attachment window that *this* surface owns — those (PDFs, nested canvases) handle their… | `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:54-57` |
| [`registerDropTarget`](#interface-registerDropTarget) | function | ×1 | ×1 | Register `el` as a drop surface; returns the unregister function. | `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:17-20` |
| [`remapAcrossCanvases`](#interface-remapAcrossCanvases) | function | ×1 | ×1 | Rewrite a stroke from one canvas's units into another's, going through client px, so it keeps both its position and its… | `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:26-36` |
| [`CanvasSurface`](#interface-CanvasSurface) | interface | ×0 | ×0 | A canvas surface as the transfer sees it: where it sits on screen, and how it maps its own units onto that. `rect` only… | `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:12` |

<a id="interface-StrokeDrop"></a>

**`StrokeDrop`** · `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:13` · type · ×1 files · ×1 uses

```ts
export type StrokeDrop
```

<a id="interface-dropTargetAt"></a>

**`dropTargetAt`** · `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:39-47` · function · ×1 files · ×1 uses

```ts
export function dropTargetAt(x: number, y: number, self: HTMLElement | null): StrokeDrop | null
```

Innermost registered surface under the point, skipping the one being dragged from — walking up from the topmost element is what picks the nested window over its host.

<a id="interface-inOwnAttachment"></a>

**`inOwnAttachment`** · `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:54-57` · function · ×1 files · ×2 uses

```ts
export function inOwnAttachment(target: EventTarget | null, el: HTMLElement): boolean
```

True when an event landed in an attachment window that *this* surface owns — those
(PDFs, nested canvases) handle their own scroll and zoom, so the host must keep its
hands off. Containment is the whole point: a nested canvas's own container also sits
inside an attachment element, its own, and that one must still zoom itself. Native
listeners run before React's synthetic dispatch, so a JSX stopPropagation can't do it.

<a id="interface-registerDropTarget"></a>

**`registerDropTarget`** · `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:17-20` · function · ×1 files · ×1 uses

```ts
export function registerDropTarget(el: HTMLElement, drop: StrokeDrop): () => void
```

Register `el` as a drop surface; returns the unregister function.

<a id="interface-remapAcrossCanvases"></a>

**`remapAcrossCanvases`** · `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:26-36` · function · ×1 files · ×1 uses

```ts
export function remapAcrossCanvases(stroke: StrokeData, from: CanvasSurface, to: CanvasSurface): StrokeData
```

Rewrite a stroke from one canvas's units into another's, going through client px, so
it keeps both its position and its size on screen. `width` is in canvas units, so it
takes the zoom ratio too — dropping into a canvas zoomed out 2× would otherwise double
the apparent pen thickness.

<a id="interface-CanvasSurface"></a>

**`CanvasSurface`** · `src/frontend/features/editor/canvas/attachments/canvasTransfer.ts:12` · interface · ×0 files · ×0 uses

```ts
export interface CanvasSurface
```

A canvas surface as the transfer sees it: where it sits on screen, and how it maps its own units onto that. `rect` only needs left/top, so tests can pass a bare object.
