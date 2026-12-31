# `src/frontend/features/editor/canvas/selection/useCanvasDrag.ts`

Moves and resizes frames, windows and text notes on the canvas by dragging, one undo step per drag.

It follows the pressing pointer on the whole window until release or cancel, whichever element the drag started on. The ink selection runs its own drags through the same session.

Consumes:
- The canvas zoom, to turn pointer travel into canvas units
- The attachment kind's traits, which say whether a resize may change the height

Provides:
- A generic drag session for other canvas parts, with travel since the press and an end callback that gets null on a cancel

Invariants:
- Positions are computed from the values at the press plus total travel, never added up step by step
- A session follows only its own pointer id: moves, releases and cancels of other pointers are ignored, and so is their press while it runs
- The end of a drag session closes the open history gesture; a release without a session must not: a click inside an edited text note must not split its typing into two undo steps

State:
- The running session and its press in a ref

Facts:
- A pointercancel ends the drag, otherwise the item would stick to a pointer that no longer exists
- A new press by the same pointer id replaces the session, so a lost release does not block that pointer
- Frames and PDFs keep their aspect ratio and only change width; text notes and fixed-height windows also change height
- A press without movement writes nothing

## Directory

- [`src/frontend/features/editor/canvas/selection/`](../selection.md)

## Imports

- [`src/frontend/hooks/useEventListener.ts`](../../../../hooks/useEventListener.ts.md)
- [`src/frontend/lib/domain/canvasAttachments.ts`](../../../../lib/domain/canvasAttachments.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](../../../../lib/domain/canvasDocument.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../CanvasEditor.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasResizeHandle.tsx`](../CanvasResizeHandle.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasTextNote.tsx`](../CanvasTextNote.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasAttachmentWindow.tsx`](../attachments/CanvasAttachmentWindow.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasFrameView.tsx`](../attachments/CanvasFrameView.tsx.md)
- [`src/frontend/features/editor/canvas/diagram/useDiagram.ts`](../diagram/useDiagram.ts.md)
- [`src/frontend/features/editor/canvas/selection/CanvasSelectionOverlay.tsx`](CanvasSelectionOverlay.tsx.md)
- [`src/frontend/features/editor/canvas/selection/useCanvasSelection.ts`](useCanvasSelection.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DragPress`](#interface-DragPress) | type | ×7 | ×14 | The press that starts a drag. | `src/frontend/features/editor/canvas/selection/useCanvasDrag.ts:14` |
| [`DragSession`](#interface-DragSession) | interface | ×2 | ×2 | One pointer drag: `move` gets the travel since the press in canvas units, `end` the release, or null on a cancel. | `src/frontend/features/editor/canvas/selection/useCanvasDrag.ts:17-20` |
| [`useCanvasDrag`](#interface-useCanvasDrag) | function | ×1 | ×1 | One drag at a time follows the pointer that pressed it until its release or cancel; other pointers' presses are… | `src/frontend/features/editor/canvas/selection/useCanvasDrag.ts:47-94` |

<a id="interface-DragPress"></a>

**`DragPress`** · `src/frontend/features/editor/canvas/selection/useCanvasDrag.ts:14` · type · ×7 files · ×14 uses

```ts
export type DragPress
```

The press that starts a drag.

<a id="interface-DragSession"></a>

**`DragSession`** · `src/frontend/features/editor/canvas/selection/useCanvasDrag.ts:17-20` · interface · ×2 files · ×2 uses

```ts
export interface DragSession
```

One pointer drag: `move` gets the travel since the press in canvas units, `end` the release, or null on a cancel.

<a id="interface-useCanvasDrag"></a>

**`useCanvasDrag`** · `src/frontend/features/editor/canvas/selection/useCanvasDrag.ts:47-94` · function · ×1 files · ×1 uses

```ts
export function useCanvasDrag({ liveRef, scaleRef, snapshotOnce, applyChange, endGesture }: CanvasDragOptions)
```

One drag at a time follows the pointer that pressed it until its release or cancel; other pointers' presses are ignored.
A move or resize by `startDrag` is one undo step.
