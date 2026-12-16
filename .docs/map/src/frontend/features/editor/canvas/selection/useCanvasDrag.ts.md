# `src/frontend/features/editor/canvas/selection/useCanvasDrag.ts`

?

## Directory

- [`src/frontend/features/editor/canvas/selection/`](../selection.md)

## Imports

- [`src/frontend/hooks/useEventListener.ts`](../../../../hooks/useEventListener.ts.md)
- [`src/frontend/lib/domain/canvasAttachments.ts`](../../../../lib/domain/canvasAttachments.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](../../../../lib/domain/canvasDocument.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../CanvasEditor.tsx.md)
- [`src/frontend/features/editor/canvas/selection/useCanvasSelection.ts`](useCanvasSelection.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DragSession`](#interface-DragSession) | interface | ×1 | ×1 | One pointer drag: `move` gets the travel since the press in canvas units, `end` the release. | `src/frontend/features/editor/canvas/selection/useCanvasDrag.ts:13-16` |
| [`useCanvasDrag`](#interface-useCanvasDrag) | function | ×1 | ×1 | Window-level pointer drags: one session at a time follows the pointer until release, which also closes the history… | `src/frontend/features/editor/canvas/selection/useCanvasDrag.ts:44-87` |

<a id="interface-DragSession"></a>

**`DragSession`** · `src/frontend/features/editor/canvas/selection/useCanvasDrag.ts:13-16` · interface · ×1 files · ×1 uses

```ts
export interface DragSession
```

One pointer drag: `move` gets the travel since the press in canvas units, `end` the release.

<a id="interface-useCanvasDrag"></a>

**`useCanvasDrag`** · `src/frontend/features/editor/canvas/selection/useCanvasDrag.ts:44-87` · function · ×1 files · ×1 uses

```ts
export function useCanvasDrag({ liveRef, scaleRef, snapshotOnce, applyChange, endGesture }: CanvasDragOptions)
```

Window-level pointer drags: one session at a time follows the pointer until release, which also closes the history gesture.
`startDrag` moves or resizes frames, attachments and text notes, one undo step per drag.
