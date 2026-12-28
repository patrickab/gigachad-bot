# `src/frontend/features/editor/canvas/selection/CanvasSelectionOverlay.tsx`

Draws the canvas's selection visuals: lasso outline, copy and delete buttons, and the capture rectangle.

Consumes:
- Selection shape, picked strokes and drag preview from the selection hook

Provides:
- The lasso area as the handle for moving the selection, its corner for resizing

Invariants:
- During a drag it must draw the selected strokes itself, because the stroke layer hides them
- Outline and lasso trace are drawn in canvas units inside the SVG, buttons and capture box in screen units as HTML over it

Facts:
- The capture box is HTML so that it stays visible over live attachment windows
- Handles are sized by the inverse zoom and stay equally large at any zoom

## Directory

- [`src/frontend/features/editor/canvas/selection/`](../selection.md)

## Imports

- [`src/frontend/features/editor/canvas/selection/canvasSelection.ts`](canvasSelection.ts.md)
- [`src/frontend/features/editor/canvas/selection/useCanvasDrag.ts`](useCanvasDrag.ts.md)
- [`src/frontend/lib/domain/edgeRouting.ts`](../../../../lib/domain/edgeRouting.ts.md)
- [`src/frontend/lib/drawing.ts`](../../../../lib/drawing.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../CanvasEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CanvasLassoTrace`](#interface-CanvasLassoTrace) | function | ×1 | ×1 |  | `src/frontend/features/editor/canvas/selection/CanvasSelectionOverlay.tsx:92-102` |
| [`CanvasScreenshotBox`](#interface-CanvasScreenshotBox) | function | ×1 | ×1 | Screenshot rectangle between two canvas points, in screen coordinates. | `src/frontend/features/editor/canvas/selection/CanvasSelectionOverlay.tsx:105-118` |
| [`CanvasSelectionActions`](#interface-CanvasSelectionActions) | function | ×1 | ×1 | Copy and delete buttons just above the selection, in screen coordinates. | `src/frontend/features/editor/canvas/selection/CanvasSelectionOverlay.tsx:62-90` |
| [`CanvasSelectionOutline`](#interface-CanvasSelectionOutline) | function | ×1 | ×1 | The selected strokes and their lasso, which is dragged to move them; its bottom-right handle scales them. | `src/frontend/features/editor/canvas/selection/CanvasSelectionOverlay.tsx:22-59` |

<a id="interface-CanvasLassoTrace"></a>

**`CanvasLassoTrace`** · `src/frontend/features/editor/canvas/selection/CanvasSelectionOverlay.tsx:92-102` · function · ×1 files · ×1 uses

```tsx
export function CanvasLassoTrace({ points, scale }: { points: Poly; scale: number })
```

<a id="interface-CanvasScreenshotBox"></a>

**`CanvasScreenshotBox`** · `src/frontend/features/editor/canvas/selection/CanvasSelectionOverlay.tsx:105-118` · function · ×1 files · ×1 uses

```tsx
export function CanvasScreenshotBox({ from, to, scale, offset }: { from: [number, number]; to: [number, number]; scale: number; offset: Point })
```

Screenshot rectangle between two canvas points, in screen coordinates.

<a id="interface-CanvasSelectionActions"></a>

**`CanvasSelectionActions`** · `src/frontend/features/editor/canvas/selection/CanvasSelectionOverlay.tsx:62-90` · function · ×1 files · ×1 uses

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

**`CanvasSelectionOutline`** · `src/frontend/features/editor/canvas/selection/CanvasSelectionOverlay.tsx:22-59` · function · ×1 files · ×1 uses

```tsx
export function CanvasSelectionOutline({ lasso, bounds: b, strokes, selectedIds, preview, scale, onDragStart }: CanvasSelectionOutlineProps)
```

The selected strokes and their lasso, which is dragged to move them; its bottom-right handle scales them.
