# `src/frontend/features/editor/canvas/useCanvasPointer.ts`

?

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
