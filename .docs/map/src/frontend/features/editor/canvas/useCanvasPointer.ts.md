# `src/frontend/features/editor/canvas/useCanvasPointer.ts`

Decides what a press on the canvas background does: pan, clear the selection or trigger the pen button's tools.

It handles presses that the ink layer, selection and windows let bubble up to the canvas container. It also tracks the last pointer position, where typing starts a text note.

Consumes:
- The camera's pan functions and the pointer tool's button gestures

Provides:
- Whether Space is held, which tells the ink layer to pan instead of draw
- Whether the pointer is a pen, used to hide the cursor

Invariants:
- Elements that must keep the selection have to stop their press from bubbling: a press arriving here clears it, except a touch or one made while the lasso or screenshot tool is on

Facts:
- Touch is ignored here; two-finger gestures belong to the camera
- The middle mouse button acts like the pen's side button (hold selects, double-click captures) and does not pan
- A plain left drag with the mouse pans; the right button pans only for the mouse

## Directory

- [`src/frontend/features/editor/canvas/`](../canvas.md)

## Imports

- [`src/frontend/features/editor/canvas/selection/useRubberBand.ts`](selection/useRubberBand.ts.md)
- [`src/frontend/hooks/useEventListener.ts`](../../../hooks/useEventListener.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](CanvasEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useCanvasPointer`](#interface-useCanvasPointer) | function | ×1 | ×1 | Pointer handling of the canvas container: focus, pan, the pen side button and the typing position. | `src/frontend/features/editor/canvas/useCanvasPointer.ts:21-67` |

<a id="interface-useCanvasPointer"></a>

**`useCanvasPointer`** · `src/frontend/features/editor/canvas/useCanvasPointer.ts:21-67` · function · ×1 files · ×1 uses

```ts
export function useCanvasPointer({ active, screenToCanvas, pointerPointRef, rubberBand, clearSelection, startPan, movePan, endPan }: CanvasPointerOptions)
```

Pointer handling of the canvas container: focus, pan, the pen side button and the typing position.
