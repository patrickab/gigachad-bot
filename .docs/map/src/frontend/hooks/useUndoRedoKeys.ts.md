# `src/frontend/hooks/useUndoRedoKeys.ts`

React hook that binds the usual undo and redo keyboard shortcuts for a view

Consumes:
- The surrounding key scope, which limits which presses the view hears

Provides:
- Undo and redo callbacks on the Ctrl or Cmd shortcuts, with the browser's own action prevented

Invariants:
- The undo check must come before the redo check: redo also matches the physical Y key, which is labelled Z on QWERTZ keyboards
- Presses inside inputs, textareas and contenteditable elements stay with that field

Facts:
- The listener is on the window, so several enabled users in one key scope all react unless each passes a check that accepts only its own event targets

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imports

- [`src/frontend/contexts/KeyScope.tsx`](../contexts/KeyScope.tsx.md)
- [`src/frontend/hooks/useEventListener.ts`](useEventListener.ts.md)
- [`src/frontend/lib/utils.ts`](../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../features/editor/canvas/CanvasEditor.tsx.md)
- [`src/frontend/features/editor/pdf/AnnotatedPdfViewer.tsx`](../features/editor/pdf/AnnotatedPdfViewer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useUndoRedoKeys`](#interface-useUndoRedoKeys) | function | ×2 | ×2 | Ctrl/Cmd+Z undoes, Ctrl/Cmd+Shift+Z and Ctrl/Cmd+Y redo. Every enabled view of a key scope hears each press: with… | `src/frontend/hooks/useUndoRedoKeys.ts:12-32` |

<a id="interface-useUndoRedoKeys"></a>

**`useUndoRedoKeys`** · `src/frontend/hooks/useUndoRedoKeys.ts:12-32` · function · ×2 files · ×2 uses

```ts
export function useUndoRedoKeys(
  undo: () => void,
  redo: () => void,
  enabled: boolean,
  isOwnTarget: (target: EventTarget | null) => boolean = () => true,
)
```

Ctrl/Cmd+Z undoes, Ctrl/Cmd+Shift+Z and Ctrl/Cmd+Y redo.
Every enabled view of a key scope hears each press: with several at once `isOwnTarget` must accept it in only one.
