# `src/frontend/features/editor/canvas/ink/useInkSurface.ts`

?

## Directory

- [`src/frontend/features/editor/canvas/ink/`](../ink.md)

## Imports

- [`src/frontend/features/editor/canvas/CanvasToolbar.tsx`](../CanvasToolbar.tsx.md)
- [`src/frontend/features/editor/canvas/ink/canvasInk.ts`](canvasInk.ts.md)
- [`src/frontend/features/editor/canvas/selection/useRubberBand.ts`](../selection/useRubberBand.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](../../../../lib/domain/canvasDocument.ts.md)
- [`src/frontend/lib/drawing.ts`](../../../../lib/drawing.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasContextMenu.tsx`](../CanvasContextMenu.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../CanvasEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CanvasContextMenuAt`](#interface-CanvasContextMenuAt) | type | ×1 | ×1 | Where the long-press menu opens, in container px, and the canvas point it acts on. | `src/frontend/features/editor/canvas/ink/useInkSurface.ts:21` |
| [`useInkSurface`](#interface-useInkSurface) | function | ×1 | ×1 | Pointer handling of the canvas's drawing layer: pen strokes, the eraser and rubber bands. | `src/frontend/features/editor/canvas/ink/useInkSurface.ts:54-232` |

<a id="interface-CanvasContextMenuAt"></a>

**`CanvasContextMenuAt`** · `src/frontend/features/editor/canvas/ink/useInkSurface.ts:21` · type · ×1 files · ×1 uses

```ts
export type CanvasContextMenuAt
```

Where the long-press menu opens, in container px, and the canvas point it acts on.

<a id="interface-useInkSurface"></a>

**`useInkSurface`** · `src/frontend/features/editor/canvas/ink/useInkSurface.ts:54-232` · function · ×1 files · ×1 uses

```ts
export function useInkSurface({
  containerRef, screenToCanvas, scaleRef, liveRef, applyChange, commit, snapshotOnce, endGesture,
  ink, rubberBand, spaceDown, clearSelection, onBandFinished,
}: InkSurfaceOptions)
```

Pointer handling of the canvas's drawing layer: pen strokes, the eraser and rubber bands.

- The in-progress stroke lives in a ref and renders imperatively through `livePathRef`, so a pointermove never re-renders the editor
- Holding the pen still mid-stroke snaps the stroke into a straight line from its start
- A long press opens the context menu; its timers are cleared on unmount
