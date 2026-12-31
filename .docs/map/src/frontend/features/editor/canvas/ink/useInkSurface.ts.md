# `src/frontend/features/editor/canvas/ink/useInkSurface.ts`

Handles pointer input on the drawing layer: pen strokes, erasing, and dragging a lasso or capture box.

It sits on the canvas SVG and gets a press before the canvas container does, except on frame controls and the selection shape, which keep theirs; what it does not claim bubbles up to the container and pans. Finished strokes are committed to the document as one undo step each.

Consumes:
- The selected ink settings, and the shared rules for which pointer draws or erases
- The pointer tool, which switches a drag from inking to lasso or capture

Provides:
- Holding still for half a second mid-stroke turns the stroke into a straight line
- Reports a finished lasso or capture band with its end point

Invariants:
- The stroke in progress is drawn by writing to the SVG path directly: state updates per pointer move would re-render the whole editor
- Only the pointer that started a stroke or an erase may extend or finish it, since capture can deliver late events of another device
- A stroke and an erase capture their pointer, so a release outside the canvas still ends them; nothing else closes the history gesture of an erase
- Release, cancel and lost capture share one handler, which must tolerate being called twice

State:
- The running gesture is kept in a ref for the handlers and in state for rendering; the points only in a ref

Facts:
- Touch neither draws, erases nor drags a band: its presses are left to the canvas container
- An erase also ends on a move of its pointer without a pressed button, for a release that never arrived
- While one pointer erases, a press of another one is ignored here
- An eraser pass is one undo step and leaves none when it hits nothing
- The eraser radius is fixed on screen, so it covers more of the canvas when zoomed out
- While Space is held the press is left to panning

## Directory

- [`src/frontend/features/editor/canvas/ink/`](../ink.md)

## Imports

- [`src/frontend/features/editor/canvas/diagram/useDiagram.ts`](../diagram/useDiagram.ts.md)
- [`src/frontend/features/editor/canvas/ink/InkTools.tsx`](InkTools.tsx.md)
- [`src/frontend/features/editor/canvas/ink/canvasInk.ts`](canvasInk.ts.md)
- [`src/frontend/features/editor/canvas/ink/recognizeShape.ts`](recognizeShape.ts.md)
- [`src/frontend/features/editor/canvas/selection/useRubberBand.ts`](../selection/useRubberBand.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](../../../../lib/domain/canvasDocument.ts.md)
- [`src/frontend/lib/domain/diagramGeometry.ts`](../../../../lib/domain/diagramGeometry.ts.md)
- [`src/frontend/lib/drawing.ts`](../../../../lib/drawing.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../CanvasEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useInkSurface`](#interface-useInkSurface) | function | ×1 | ×1 | The stroke being drawn is written to `livePathRef` without rendering. Holding the pen still turns a closed outline into… | `src/frontend/features/editor/canvas/ink/useInkSurface.ts:60-224` |

<a id="interface-useInkSurface"></a>

**`useInkSurface`** · `src/frontend/features/editor/canvas/ink/useInkSurface.ts:60-224` · function · ×1 files · ×1 uses

```ts
export function useInkSurface({
  screenToCanvas, scaleRef, liveRef, applyChange, commit, snapshotOnce, endGesture,
  ink, connectionLines, rubberBand, spaceDown, clearSelection, onBandFinished,
}: InkSurfaceOptions)
```

The stroke being drawn is written to `livePathRef` without rendering. Holding the pen still turns a closed outline into
its shape and straightens any other stroke, which connects two shapes when it leads from one to the other.
