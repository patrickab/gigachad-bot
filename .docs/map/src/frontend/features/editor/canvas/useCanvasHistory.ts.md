# `src/frontend/features/editor/canvas/useCanvasHistory.ts`

Undo and redo for a canvas or annotated PDF, sparing the edits other people make during or after a step.

Each local gesture (a stroke, a drag, a text edit) becomes one entry holding the document before and after it. Undo replays only the difference between the two on the live document, so changes made remotely after the gesture stay; those that arrive while it is open are moved into its start document and so drop out of the difference. The editor's local document writes pass through here. A second hook holds a step back until text unsaved in the windows it would remove is stored.

Consumes:
- The domain's diff and restore functions for canvas documents
- The registry of open document editors, to save those in windows a step removes

Provides:
- Ways to write: one undoable step, a gesture of many writes counted as one step, a write without an undo step, and an outside change no local gesture made
- Opening a gesture only if none is open, for writes such as typing that continue one which another edit or an undo may have ended
- A live reference to the latest document for long-lived event listeners
- Undo and redo report whether anything was travelled, so the caller can drop a stale selection
- An undo or redo that first saves the open editors of the attachment windows it removes, and calls back after a step taken

Invariants:
- Writes must go through this hook: it updates the live reference in the same tick, so a second write before the next render builds on the first
- During a gesture a live document that is not the gesture's latest write counts as changed from outside
- The document before a gesture must be read outside state updaters, which run after the live reference already holds the change

State:
- Undo and redo stacks in component state, at most 50 undo steps; they are lost on unmount
- The open gesture in a ref

Facts:
- A step held for a save is not taken when the save is refused, when the editor went away, when the next step is another one by then, or when undo or redo was asked again meanwhile
- An outside change during a gesture that has not written yet is moved into its start document at once, or its first write would make that change undoable
- When another client changes the entity a gesture is editing, only the fields it changed enter the start document, so undoing a drag keeps text typed elsewhere
- An entity changed by another client after the gesture's last write is skipped by undo and redo as a whole
- A gesture enters the undo stack only with its first write, so a click that changes nothing leaves no empty step
- A write while no gesture is open is applied without an undo step; window state and titles rely on that
- Opening a gesture clears the redo stack

## Directory

- [`src/frontend/features/editor/canvas/`](../canvas.md)

## Imports

- [`src/frontend/features/editor/openDocuments.ts`](../openDocuments.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](../../../lib/domain/canvasDocument.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](CanvasEditor.tsx.md)
- [`src/frontend/features/editor/pdf/AnnotatedPdfViewer.tsx`](../pdf/AnnotatedPdfViewer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useCanvasHistory`](#interface-useCanvasHistory) | function | ×2 | ×2 | Every local write of the document goes through here. Undo and redo replay only the gesture's own changes, so what… | `src/frontend/features/editor/canvas/useCanvasHistory.ts:38-126` |
| [`useTravelOnceSaved`](#interface-useTravelOnceSaved) | function | ×1 | ×1 | A function that undoes or redoes a step of `history` once the open editors of the attachment windows it removes are… | `src/frontend/features/editor/canvas/useCanvasHistory.ts:133-155` |

<a id="interface-useCanvasHistory"></a>

**`useCanvasHistory`** · `src/frontend/features/editor/canvas/useCanvasHistory.ts:38-126` · function · ×2 files · ×2 uses

```ts
export function useCanvasHistory(doc: CanvasDocument, onChange: (doc: CanvasDocument) => void)
```

Every local write of the document goes through here. Undo and redo replay only the gesture's own changes,
so what others changed stays, and return whether there was a step to take.

<a id="interface-useTravelOnceSaved"></a>

**`useTravelOnceSaved`** · `src/frontend/features/editor/canvas/useCanvasHistory.ts:133-155` · function · ×1 files · ×1 uses

```ts
export function useTravelOnceSaved(history: ReturnType<typeof useCanvasHistory>, onTravelled: () => void)
```

A function that undoes or redoes a step of `history` once the open editors of the attachment windows it removes are
saved, at once without one. The step is not taken when a save is refused, whose editor shows why, or when meanwhile
the history moved on, went away or was asked to travel again. `onTravelled` runs after a step taken.
