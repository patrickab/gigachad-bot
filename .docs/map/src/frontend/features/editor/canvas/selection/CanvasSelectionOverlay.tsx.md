# `src/frontend/features/editor/canvas/selection/CanvasSelectionOverlay.tsx`

Draws the canvas's selection visuals: outlines, lasso, copy and delete buttons, and the capture rectangle.

Consumes:
- Selection shape, picked strokes and shapes, and the drag preview with its stroke offset, passed in by the canvas editor from the selection hook

Provides:
- The lasso area as the handle for moving the selection, and a corner handle of its bounds for resizing it

Invariants:
- During a drag it must draw the selected strokes itself, because the stroke layer hides them
- Only the strokes are shifted by the stroke offset: shapes, lasso and bounds must arrive already moved
- Outlines and lasso trace are drawn in canvas units inside the SVG, buttons and capture box in screen units as HTML over it

Facts:
- A move shifts the stroke group by a transform instead of passing moved strokes, whose outlines are costly to compute
- The capture box is HTML so that it stays visible over live attachment windows
- Handles are sized by the inverse zoom and stay equally large at any zoom

## Directory

- [`src/frontend/features/editor/canvas/selection/`](../selection.md)

## Imports

- [`src/frontend/features/editor/canvas/selection/canvasSelection.ts`](canvasSelection.ts.md)
- [`src/frontend/features/editor/canvas/selection/useCanvasDrag.ts`](useCanvasDrag.ts.md)
- [`src/frontend/lib/diagramDrawing.ts`](../../../../lib/diagramDrawing.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](../../../../lib/domain/canvasDocument.ts.md)
- [`src/frontend/lib/domain/edgeRouting.ts`](../../../../lib/domain/edgeRouting.ts.md)
- [`src/frontend/lib/drawing.ts`](../../../../lib/drawing.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../CanvasEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CanvasLassoTrace`](#interface-CanvasLassoTrace) | function | ×1 | ×1 |  | `src/frontend/features/editor/canvas/selection/CanvasSelectionOverlay.tsx:100-110` |
| [`CanvasScreenshotBox`](#interface-CanvasScreenshotBox) | function | ×1 | ×1 | Screenshot rectangle between two canvas points, in screen coordinates. | `src/frontend/features/editor/canvas/selection/CanvasSelectionOverlay.tsx:113-126` |
| [`CanvasSelectionActions`](#interface-CanvasSelectionActions) | function | ×1 | ×1 | Copy and delete buttons just above the selection, in screen coordinates. | `src/frontend/features/editor/canvas/selection/CanvasSelectionOverlay.tsx:70-98` |
| [`CanvasSelectionOutline`](#interface-CanvasSelectionOutline) | function | ×1 | ×1 | The outlines of the selected strokes and shapes and their lasso, which is dragged to move them; its bottom-right handle… | `src/frontend/features/editor/canvas/selection/CanvasSelectionOverlay.tsx:27-67` |

<a id="interface-CanvasLassoTrace"></a>

**`CanvasLassoTrace`** · `src/frontend/features/editor/canvas/selection/CanvasSelectionOverlay.tsx:100-110` · function · ×1 files · ×1 uses

```tsx
export function CanvasLassoTrace({ points, scale }: { points: Poly; scale: number })
```

<a id="interface-CanvasScreenshotBox"></a>

**`CanvasScreenshotBox`** · `src/frontend/features/editor/canvas/selection/CanvasSelectionOverlay.tsx:113-126` · function · ×1 files · ×1 uses

```tsx
export function CanvasScreenshotBox({ from, to, scale, offset }: { from: [number, number]; to: [number, number]; scale: number; offset: Point })
```

Screenshot rectangle between two canvas points, in screen coordinates.

<a id="interface-CanvasSelectionActions"></a>

**`CanvasSelectionActions`** · `src/frontend/features/editor/canvas/selection/CanvasSelectionOverlay.tsx:70-98` · function · ×1 files · ×1 uses

```tsx
export function CanvasSelectionActions({ bounds, scale, offset, onCopy, onDelete }: {
  bounds: SelBox
  scale: number
  offset: Point
  onCopy: () => void
  onDelete: () => void
})
```

Copy and delete buttons just above the selection, in screen coordinates.

<a id="interface-CanvasSelectionOutline"></a>

**`CanvasSelectionOutline`** · `src/frontend/features/editor/canvas/selection/CanvasSelectionOverlay.tsx:27-67` · function · ×1 files · ×1 uses

```tsx
export function CanvasSelectionOutline({ lasso, bounds: b, strokes, strokeOffset, shapes, selectedIds, isDragged, scale, onDragStart }: CanvasSelectionOutlineProps)
```

The outlines of the selected strokes and shapes and their lasso, which is dragged to move them; its bottom-right handle scales them.
