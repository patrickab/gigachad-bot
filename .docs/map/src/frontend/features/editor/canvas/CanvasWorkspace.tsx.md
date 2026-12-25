# `src/frontend/features/editor/canvas/CanvasWorkspace.tsx`

The canvas mode of a tab: an unsaved scratch canvas, or the canvas document the user selected.

With nothing selected it offers a scratch canvas that has no file yet and survives in the browser's storage. Saving it (Alt+S) turns it into a named canvas of the open project, or a loose note without a project, and opens that document.

Consumes:
- Browser local storage for the scratch canvas
- The document API, which creates the named canvas file and refuses a taken name

Provides:
- Restores the last scratch canvas on mount; corrupt stored content starts empty
- Reports a newly saved canvas with its scope, so the tab can select it

Invariants:
- A canvas selection carries its owning scope: a project slug, or an empty string for loose notes
- The pending scratch write must be flushed on unmount, since unmounting cancels the debounce
- A tab writes the scratch only while its canvas differs from the one it last loaded or stored, else closing it would overwrite newer work of another tab

State:
- The scratch canvas lives in component state and, 500 ms after the last change, in local storage
- A ref holds the canvas this tab last loaded or stored; a write that storage refuses leaves it unchanged, so the next save retries

Facts:
- Scratch writes are debounced because serializing the whole canvas into synchronous storage would stall drawing
- All tabs and projects share one scratch storage key and a mounted tab does not reread it: of two tabs that both draw, the last writer wins
- After a successful save the scratch is emptied; on failure, a taken name included, dialog, name and drawing stay and the reason is shown

## Directory

- [`src/frontend/features/editor/canvas/`](../canvas.md)

## Imports

- [`src/frontend/components/ui/SaveAsModal.tsx`](../../../components/ui/SaveAsModal.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../../contexts/TabContext.tsx.md)
- [`src/frontend/features/editor/DocumentEditor.tsx`](../DocumentEditor.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](CanvasEditor.tsx.md)
- [`src/frontend/hooks/useAsyncAction.ts`](../../../hooks/useAsyncAction.ts.md)
- [`src/frontend/hooks/useEventListener.ts`](../../../hooks/useEventListener.ts.md)
- [`src/frontend/hooks/useModeLabel.ts`](../../../hooks/useModeLabel.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](../../../lib/domain/canvasDocument.ts.md)
- [`src/frontend/lib/storage.ts`](../../../lib/storage.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/LazyCanvas.ts`](LazyCanvas.ts.md)
- [`src/frontend/features/editor/canvas/useCanvasView.ts`](useCanvasView.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CanvasSelection`](#interface-CanvasSelection) | interface | ×1 | ×3 | A canvas selection carries its owning scope: "" = chat_histories/_notes, otherwise a project slug. | `src/frontend/features/editor/canvas/CanvasWorkspace.tsx:18-21` |
| [`CanvasWorkspace`](#interface-CanvasWorkspace) | function | ×0 | ×0 |  | `src/frontend/features/editor/canvas/CanvasWorkspace.tsx:44-113` |

<a id="interface-CanvasSelection"></a>

**`CanvasSelection`** · `src/frontend/features/editor/canvas/CanvasWorkspace.tsx:18-21` · interface · ×1 files · ×3 uses

```tsx
export interface CanvasSelection
```

A canvas selection carries its owning scope: "" = chat_histories/_notes, otherwise a project slug.

<a id="interface-CanvasWorkspace"></a>

**`CanvasWorkspace`** · `src/frontend/features/editor/canvas/CanvasWorkspace.tsx:44-113` · function · ×0 files · ×0 uses

```tsx
export function CanvasWorkspace({ selected, slug, onCloseEditor, onCreated, onModeLabel, editorModel }: CanvasWorkspaceProps)
```
