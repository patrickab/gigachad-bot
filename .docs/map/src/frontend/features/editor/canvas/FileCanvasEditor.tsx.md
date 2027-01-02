# `src/frontend/features/editor/canvas/FileCanvasEditor.tsx`

Editor for a canvas kept as a file in a file root, autosaving back to that file.

Unlike a database canvas, such a file has no live collaboration: the whole document is read on opening, read again when the file changes on disk while nothing is unsaved, and written back as text. Each write carries the text it was made from, so a change made elsewhere is not silently overwritten, and a drawing that could not be written is kept on the device.

Consumes:
- The root file document hook, which loads, tracks, restores and writes the file's text, here taking a new path as a rename
- The root file write API, which refuses with 409 a canvas whose stored text is not the one the edit was made from, and one whose file is gone
- The unsaved-edit store in browser storage, under the `file-canvas` keys

Provides:
- Autosave one second after the last edit; the save shortcut (modifier plus S or Enter) writes at once, only while its tab is in front
- A failed save is shown above the canvas until a later save succeeds
- After a save refused over the stored text or for a gone file, autosave and the save on closing write nothing until a save the user asks for succeeds; it replaces a changed file, and writes a gone file anew only when asked a second time
- A drawing whose save failed or was refused, also while closing, is restored on reopening with a message that it had not been saved, then saved or refused like any edit
- A renamed canvas keeps its drawing, is saved to the new path, and its kept copy moves there

Invariants:
- A file that cannot be read or is no valid canvas shows a message instead of an empty canvas, because autosave could then overwrite its content; a confirmed-missing or blank file starts as an empty canvas
- The save shortcut does nothing while that message shows: after a disk change the hook still holds the older drawing
- A host showing another file must mount a fresh editor: a new path counts as a rename, and the pending drawing would be saved to it
- An automatic save never replaces a text that refused it and never brings back a deleted file
- The kept copy keeps the base from before a refusal, also when later drawing is added to it, so reopening cannot overwrite the newer file
- A successful save removes the kept copy only if it is the one this window wrote or restored

State:
- The kept copy lives in browser storage per path until its own window saves successfully or the file already holds the drawing

Facts:
- The copy is stored inside the write function, not in component state, because a save can fail after the editor closed
- A save can end after a rename, so the kept copy's path is read from a ref
- There is one copy per path: two windows that both fail to save overwrite each other's
- A save that failed for another reason than a refusal or a gone file is not retried by itself: the next edit, the save shortcut or closing writes again
- A requested save also writes unchanged text, an autosave skips it
- The restore message stays until the editor closes, and a save error takes its place
- There is no control to discard a restored drawing

## Directory

- [`src/frontend/features/editor/canvas/`](../canvas.md)

## Imports

- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/contexts/KeyScope.tsx`](../../../contexts/KeyScope.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../../contexts/TabContext.tsx.md)
- [`src/frontend/features/editor/EditorShell.tsx`](../EditorShell.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](CanvasEditor.tsx.md)
- [`src/frontend/hooks/useDebouncedSave.ts`](../../../hooks/useDebouncedSave.ts.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/hooks/useEventListener.ts`](../../../hooks/useEventListener.ts.md)
- [`src/frontend/hooks/useRootFileDocument.ts`](../../../hooks/useRootFileDocument.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](../../../lib/domain/canvasDocument.ts.md)
- [`src/frontend/lib/perf/index.ts`](../../../lib/perf/index.ts.md)
- [`src/frontend/lib/storage.ts`](../../../lib/storage.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/LazyCanvas.ts`](LazyCanvas.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FileCanvasEditor`](#interface-FileCanvasEditor) | function | ×0 | ×0 |  | `src/frontend/features/editor/canvas/FileCanvasEditor.tsx:37-129` |

<a id="interface-FileCanvasEditor"></a>

**`FileCanvasEditor`** · `src/frontend/features/editor/canvas/FileCanvasEditor.tsx:37-129` · function · ×0 files · ×0 uses

```tsx
export function FileCanvasEditor({ path, slug, onClose }: FileCanvasEditorProps)
```
