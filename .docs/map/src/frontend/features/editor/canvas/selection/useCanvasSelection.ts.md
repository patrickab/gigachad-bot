# `src/frontend/features/editor/canvas/selection/useCanvasSelection.ts`

Selects ink strokes with a lasso and moves, scales, copies, deletes or hands them to another canvas.

Consumes:
- The canvas's drag session, which follows the pressing pointer until release or cancel
- The registry of mounted canvases, to find the one under the pointer on release

Provides:
- Receives strokes dropped from another canvas at the same place and size on screen
- A preview of the dragged strokes, while the document stays untouched until the drag ends

Invariants:
- Each drag frame maps from the geometry at the press; repeated small steps would drift
- A drag must not write the document before it ends: that would re-serialize the whole canvas per pointer move
- When handing ink over, this canvas removes it before the other one adds it, and the second write must see the first

State:
- Selected stroke ids, the lasso shape and the drag preview live in the component

Facts:
- A cancelled drag keeps the ink at its last dragged place and never hands it over
- Dropping ink into another canvas costs one undo step on each side
- Only a move can hand ink over, a resize never does
- After copying, the copies are selected instead of the originals
- A lasso of fewer than three points leaves the selection as it is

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
| [`useCanvasSelection`](#interface-useCanvasSelection) | function | ×1 | ×1 | Select, move, scale, duplicate and hand over strokes. A freehand lasso picks strokes by id; once released it becomes… | `src/frontend/features/editor/canvas/selection/useCanvasSelection.ts:29-142` |

<a id="interface-useCanvasSelection"></a>

**`useCanvasSelection`** · `src/frontend/features/editor/canvas/selection/useCanvasSelection.ts:29-142` · function · ×1 files · ×1 uses

```ts
export function useCanvasSelection({ liveRef, containerRef, scaleRef, offsetRef, commit, beginDrag }: CanvasSelectionOptions)
```

Select, move, scale, duplicate and hand over strokes. A freehand lasso picks strokes by id; once
released it becomes the bounding box of what it caught, which is what you then drag, resize or copy.
