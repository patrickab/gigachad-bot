# `src/frontend/hooks/useUndoRedoKeys.ts`

?

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imports

- [`src/frontend/hooks/useEventListener.ts`](useEventListener.ts.md)
- [`src/frontend/lib/utils.ts`](../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../features/editor/canvas/CanvasEditor.tsx.md)
- [`src/frontend/features/editor/pdf/AnnotatedPdfViewer.tsx`](../features/editor/pdf/AnnotatedPdfViewer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useUndoRedoKeys`](#interface-useUndoRedoKeys) | function | ×2 | ×2 | Ctrl/Cmd+Z undoes, Ctrl/Cmd+Shift+Z and Ctrl/Cmd+Y redo, while `enabled`. `skipEditable` leaves presses inside text… | `src/frontend/hooks/useUndoRedoKeys.ts:7-21` |

<a id="interface-useUndoRedoKeys"></a>

**`useUndoRedoKeys`** · `src/frontend/hooks/useUndoRedoKeys.ts:7-21` · function · ×2 files · ×2 uses

```ts
export function useUndoRedoKeys(undo: () => void, redo: () => void, enabled: boolean, skipEditable = false)
```

Ctrl/Cmd+Z undoes, Ctrl/Cmd+Shift+Z and Ctrl/Cmd+Y redo, while `enabled`. `skipEditable` leaves presses inside text fields alone.
