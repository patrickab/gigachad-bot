# `src/frontend/features/editor/canvas/selection/CanvasSelectionOverlay.tsx`

?

## Directory

- [`src/frontend/features/editor/canvas/selection/`](../selection.md)

## Imports

- [`src/frontend/features/editor/canvas/ink/canvasInk.ts`](../ink/canvasInk.ts.md)
- [`src/frontend/features/editor/canvas/selection/canvasSelection.ts`](canvasSelection.ts.md)
- [`src/frontend/lib/domain/edgeRouting.ts`](../../../../lib/domain/edgeRouting.ts.md)
- [`src/frontend/lib/drawing.ts`](../../../../lib/drawing.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../CanvasEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CanvasLassoTrace`](#interface-CanvasLassoTrace) | function | ×1 | ×1 | In-progress lasso — the pen-button or toolbar drag traces the selection outline freehand (canvas space). | `src/frontend/features/editor/canvas/selection/CanvasSelectionOverlay.tsx:98-108` |
| [`CanvasScreenshotBox`](#interface-CanvasScreenshotBox) | function | ×1 | ×1 | Screenshot drag rectangle between two canvas points, above live attachments so it stays visible over a PDF (screen… | `src/frontend/features/editor/canvas/selection/CanvasSelectionOverlay.tsx:111-124` |
| [`CanvasSelectionActions`](#interface-CanvasSelectionActions) | function | ×1 | ×1 | Duplicate / delete buttons, anchored just above the lasso's bounds (in screen space). | `src/frontend/features/editor/canvas/selection/CanvasSelectionOverlay.tsx:67-95` |
| [`CanvasSelectionOutline`](#interface-CanvasSelectionOutline) | function | ×1 | ×1 | Stroke selection in canvas space — highlighted outlines plus the freehand lasso fill, which is what you drag to move… | `src/frontend/features/editor/canvas/selection/CanvasSelectionOverlay.tsx:25-64` |

<a id="interface-CanvasLassoTrace"></a>

**`CanvasLassoTrace`** · `src/frontend/features/editor/canvas/selection/CanvasSelectionOverlay.tsx:98-108` · function · ×1 files · ×1 uses

```tsx
export function CanvasLassoTrace({ points, scale }: { points: Poly; scale: number })
```

In-progress lasso — the pen-button or toolbar drag traces the selection outline freehand (canvas space).

<a id="interface-CanvasScreenshotBox"></a>

**`CanvasScreenshotBox`** · `src/frontend/features/editor/canvas/selection/CanvasSelectionOverlay.tsx:111-124` · function · ×1 files · ×1 uses

```tsx
export function CanvasScreenshotBox({ from, to, scale, offset }: { from: [number, number]; to: [number, number]; scale: number; offset: Point })
```

Screenshot drag rectangle between two canvas points, above live attachments so it stays visible over a PDF (screen space).

<a id="interface-CanvasSelectionActions"></a>

**`CanvasSelectionActions`** · `src/frontend/features/editor/canvas/selection/CanvasSelectionOverlay.tsx:67-95` · function · ×1 files · ×1 uses

```tsx
export function CanvasSelectionActions({ bounds, scale, offset, onCopy, onDelete }: {
  bounds: SelBox
  scale: number
  offset: Point
  onCopy: () => void
  onDelete: () => void
})
```

Duplicate / delete buttons, anchored just above the lasso's bounds (in screen space).

<a id="interface-CanvasSelectionOutline"></a>

**`CanvasSelectionOutline`** · `src/frontend/features/editor/canvas/selection/CanvasSelectionOverlay.tsx:25-64` · function · ×1 files · ×1 uses

```tsx
export function CanvasSelectionOutline({ lasso, bounds: b, strokes, selectedIds, preview, scale, onDragStart }: CanvasSelectionOutlineProps)
```

Stroke selection in canvas space — highlighted outlines plus the freehand lasso fill, which is
what you drag to move them together. One handle at the shape's bottom-right scales it
diagonally; it is sized in `u` so it stays a constant, thumb-findable size at any zoom.
