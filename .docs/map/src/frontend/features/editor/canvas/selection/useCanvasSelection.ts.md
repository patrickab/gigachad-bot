# `src/frontend/features/editor/canvas/selection/useCanvasSelection.ts`

?

## Directory

- [`src/frontend/features/editor/canvas/selection/`](../selection.md)

## Imports

- [`src/frontend/features/editor/canvas/attachments/canvasTransfer.ts`](../attachments/canvasTransfer.ts.md)
- [`src/frontend/features/editor/canvas/selection/canvasSelection.ts`](canvasSelection.ts.md)
- [`src/frontend/features/editor/canvas/selection/useCanvasDrag.ts`](useCanvasDrag.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](../../../../lib/domain/canvasDocument.ts.md)
- [`src/frontend/lib/domain/edgeRouting.ts`](../../../../lib/domain/edgeRouting.ts.md)
- [`src/frontend/lib/drawing.ts`](../../../../lib/drawing.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../CanvasEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useCanvasSelection`](#interface-useCanvasSelection) | function | ×1 | ×1 | Select, move, scale, duplicate and hand over strokes. A freehand lasso picks strokes by id; once released it becomes… | `src/frontend/features/editor/canvas/selection/useCanvasSelection.ts:26-139` |

<a id="interface-useCanvasSelection"></a>

**`useCanvasSelection`** · `src/frontend/features/editor/canvas/selection/useCanvasSelection.ts:26-139` · function · ×1 files · ×1 uses

```ts
export function useCanvasSelection({ liveRef, containerRef, scaleRef, offsetRef, commit, beginDrag }: CanvasSelectionOptions)
```

Select, move, scale, duplicate and hand over strokes. A freehand lasso picks strokes by id; once
released it becomes the bounding box of what it caught, which is what you then drag, resize or copy.
