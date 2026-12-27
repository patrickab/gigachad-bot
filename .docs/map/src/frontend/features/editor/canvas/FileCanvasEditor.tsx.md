# `src/frontend/features/editor/canvas/FileCanvasEditor.tsx`

Full-screen editor for a canvas kept as a file in a file root, autosaving back to that file.

Unlike a database canvas, such a file has no live collaboration: the whole document is read on opening, read again when the file changes on disk while nothing is unsaved, and written back as text. Each write carries the text it was made from, so a change made elsewhere is not silently overwritten, and a drawing that could not be written is kept on the device.

Consumes:
- The root file document hook, which loads, tracks, restores and writes the file's text
- The root file write API, which refuses with 409 a canvas whose stored text is not the one the edit was made from
- The unsaved-edit store in browser storage, under the `file-canvas` keys

Provides:
- Autosave one second after the last edit; the save shortcut (modifier plus S or Enter) writes at once, only while its tab is in front
- A failed save is shown above the canvas until a later save succeeds
- After a refused save, autosave and the save on closing write nothing until a save the user asks for succeeds, which replaces the file
- A drawing whose save failed or was refused, also while closing, is restored on reopening with a message that it had not been saved, then saved or refused like any edit

Invariants:
- A file that cannot be read or is no valid canvas shows a message instead of an empty canvas, because autosave could then overwrite its content; a confirmed-missing or blank file starts as an empty canvas
- The save shortcut does nothing while that message shows: after a disk change the hook still holds the older drawing
- Mounted once per path: kept across a path change, a pending drawing would be saved into the other file
- An automatic save never replaces a text that refused it
- The kept copy keeps the base from before a refusal, also when later drawing is added to it, so reopening cannot overwrite the newer file
- A successful save removes the kept copy only if it is the one this window wrote or restored

State:
- The kept copy lives in browser storage per path until its own window saves successfully or the file already holds the drawing

Facts:
- The copy is stored inside the write function, not in component state, because a save can fail after the editor closed
- There is one copy per path: two windows that both fail to save overwrite each other's
- A save that failed for another reason than a refusal is not retried by itself: the next edit, the save shortcut or closing writes again
- A requested save also writes unchanged text, an autosave skips it
- The restore message stays until the editor closes, and a save error takes its place
- There is no control to discard a restored drawing

## Directory

- [`src/frontend/features/editor/canvas/`](../canvas.md)

## Imports

- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/contexts/KeyScope.tsx`](../../../contexts/KeyScope.tsx.md)
- [`src/frontend/contexts/ProjectContext.tsx`](../../../contexts/ProjectContext.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../../contexts/TabContext.tsx.md)
- [`src/frontend/features/editor/EditorShell.tsx`](../EditorShell.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](CanvasEditor.tsx.md)
- [`src/frontend/hooks/useDebouncedSave.ts`](../../../hooks/useDebouncedSave.ts.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/hooks/useEventListener.ts`](../../../hooks/useEventListener.ts.md)
- [`src/frontend/hooks/useModeLabel.ts`](../../../hooks/useModeLabel.ts.md)
- [`src/frontend/hooks/useRootFileDocument.ts`](../../../hooks/useRootFileDocument.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](../../../lib/domain/canvasDocument.ts.md)
- [`src/frontend/lib/paths.ts`](../../../lib/paths.ts.md)
- [`src/frontend/lib/perf/index.ts`](../../../lib/perf/index.ts.md)
- [`src/frontend/lib/storage.ts`](../../../lib/storage.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/LazyCanvas.ts`](LazyCanvas.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FileCanvasEditor`](#interface-FileCanvasEditor) | function | ×0 | ×0 | Full-screen overlay for a file-root canvas: loads through the file viewer, autosaves to the same file. | `src/frontend/features/editor/canvas/FileCanvasEditor.tsx:46-131` |

<a id="interface-FileCanvasEditor"></a>

**`FileCanvasEditor`** · `src/frontend/features/editor/canvas/FileCanvasEditor.tsx:46-131` · function · ×0 files · ×0 uses

```tsx
export function FileCanvasEditor({ path, slug, onClose, onModeLabel }: FileCanvasEditorProps)
```

Full-screen overlay for a file-root canvas: loads through the file viewer, autosaves to the same file.
