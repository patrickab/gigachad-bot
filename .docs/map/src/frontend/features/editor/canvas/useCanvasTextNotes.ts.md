# `src/frontend/features/editor/canvas/useCanvasTextNotes.ts`

Creates and edits the canvas's text notes: typing on the bare canvas starts one at the pointer.

Consumes:
- The canvas history's gesture functions, to fold uninterrupted typing into one undo step
- The editor's answer whether a key press belongs to this canvas or to one nested in it
- The note's textarea when it takes focus, to place the caret of a new note

Provides:
- Which note is being edited and which one takes focus
- The key handler that turns a typed character into a new note

Invariants:
- Typing inside any editable element nested in the canvas must not start a note
- A key pressed on a nested canvas bubbles to the host's handler too and must not start a note there
- The canvas history alone decides whether a note's gesture is open: typing opens one if none is, so text typed after a paste or an undo stays undoable
- A new note's creation and its uninterrupted typing are one undo step

State:
- The edited note, the note to focus, the last pointer point and which new notes are not focused yet live in the editor, not in the document

Facts:
- A new note already holds its first letter when its textarea takes focus, and the browser puts the caret before it: the caret is moved behind it, else "hi" becomes "ih"
- A reopened note keeps the browser's caret at the start; the note to focus is set for both cases, so only the record of new notes tells them apart
- Focusing an existing note ends any open gesture, because a note removed while focused never blurs
- Notes left blank are removed on blur; without an open gesture that removal gets no undo step
- Space never starts a note, it belongs to panning and the tab picker
- A new note goes to the last pointer position, or to the view's center when there was none

## Directory

- [`src/frontend/features/editor/canvas/`](../canvas.md)

## Imports

- [`src/frontend/lib/domain/canvasDocument.ts`](../../../lib/domain/canvasDocument.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](CanvasEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useCanvasTextNotes`](#interface-useCanvasTextNotes) | function | ×1 | ×1 | Text notes: typing on the bare canvas starts one at the pointer. Notes render as Markdown when unfocused; Enter… | `src/frontend/features/editor/canvas/useCanvasTextNotes.ts:29-93` |

<a id="interface-useCanvasTextNotes"></a>

**`useCanvasTextNotes`** · `src/frontend/features/editor/canvas/useCanvasTextNotes.ts:29-93` · function · ×1 files · ×1 uses

```ts
export function useCanvasTextNotes({ liveRef, snapshot, snapshotUnlessOpen, applyChange, endGesture, penColor, pointAtCenter, isOwnTarget }: CanvasTextNotesOptions)
```

Text notes: typing on the bare canvas starts one at the pointer. Notes render as Markdown when
unfocused; Enter switches from source to formatted content, clicking the rendered note reopens its textarea.
