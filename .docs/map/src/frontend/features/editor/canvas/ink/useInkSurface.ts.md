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
