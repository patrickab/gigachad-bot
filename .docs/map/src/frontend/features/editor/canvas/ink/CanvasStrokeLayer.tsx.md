# `src/frontend/features/editor/canvas/ink/CanvasStrokeLayer.tsx`

The desktop canvas's committed ink as SVG paths: highlights in one translucent group under the pen ink.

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
