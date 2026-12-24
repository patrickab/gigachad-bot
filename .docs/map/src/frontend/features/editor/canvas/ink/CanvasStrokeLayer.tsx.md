# `src/frontend/features/editor/canvas/ink/CanvasStrokeLayer.tsx`

Draws all finished pen and highlighter strokes of the canvas.

Provides:
- Can hide some strokes while a drag preview draws them elsewhere, so a drag re-renders only the selection

Invariants:
- The layer is memoized: callers must pass the same stroke array while the ink is unchanged, or every pan and zoom redraws all strokes
- Highlights share one translucent group under the pen ink, so overlapping highlights do not get darker

## Directory

- [`src/frontend/features/editor/canvas/ink/`](../ink.md)

## Imports

- [`src/frontend/lib/drawing.ts`](../../../../lib/drawing.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../CanvasEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CanvasStrokeLayer`](#interface-CanvasStrokeLayer) | constant | ×1 | ×1 | The committed ink is by far the biggest thing on the canvas, and it does not change when you pan, zoom, type in a note… | `src/frontend/features/editor/canvas/ink/CanvasStrokeLayer.tsx:12-25` |

<a id="interface-CanvasStrokeLayer"></a>

**`CanvasStrokeLayer`** · `src/frontend/features/editor/canvas/ink/CanvasStrokeLayer.tsx:12-25` · constant · ×1 files · ×1 uses

```tsx
export const CanvasStrokeLayer
```

The committed ink is by far the biggest thing on the canvas, and it does not change
when you pan, zoom, type in a note or drag a frame — memoizing it keeps those off an
O(strokes) reconciliation. `hidden` lets a drag preview take a few strokes over
without touching the layer, so a selection drag re-renders k strokes, not all of them.
Highlights share one translucent group under the pen ink, so overlaps don't stack darker.
