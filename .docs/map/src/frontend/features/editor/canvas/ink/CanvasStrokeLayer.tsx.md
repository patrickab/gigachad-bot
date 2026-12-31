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
- [`src/frontend/features/editor/canvas/camera/CanvasMinimap.tsx`](../camera/CanvasMinimap.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CanvasStrokeLayer`](#interface-CanvasStrokeLayer) | constant | ×2 | ×2 | Memoized: the ink is the biggest thing on the canvas. Highlights share one translucent group, so overlaps don't stack… | `src/frontend/features/editor/canvas/ink/CanvasStrokeLayer.tsx:8-21` |

<a id="interface-CanvasStrokeLayer"></a>

**`CanvasStrokeLayer`** · `src/frontend/features/editor/canvas/ink/CanvasStrokeLayer.tsx:8-21` · constant · ×2 files · ×2 uses

```tsx
export const CanvasStrokeLayer
```

Memoized: the ink is the biggest thing on the canvas. Highlights share one translucent group, so overlaps don't stack darker.
