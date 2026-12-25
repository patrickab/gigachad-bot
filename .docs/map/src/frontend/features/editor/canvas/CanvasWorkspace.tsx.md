# `src/frontend/features/editor/canvas/CanvasWorkspace.tsx`

The unsaved scratch canvas of a tab, with its Save As dialog.

The scratch canvas has no file yet and survives in the browser's storage. Saving it (Alt+S) turns it into a named canvas of the open project, or a loose note without a project, and hands the new path to the caller.

Consumes:
- Browser local storage for the scratch canvas
- The document API, which creates the named canvas file and refuses a taken name
- The canvas document's per-entity diff, to merge this tab's changes with another tab's, and its history replay, to take what was saved under a name out of the scratch

Provides:
- Restores the last scratch canvas on mount; corrupt stored content starts empty
- A save keeps what other tabs stored since this tab last read the scratch, and the tab shows the result
- Reports the path of a newly saved canvas

Invariants:
- The pending scratch write must be flushed on unmount, since unmounting cancels the debounce
- A tab writes the scratch only while its canvas differs from the one it last loaded or stored
- After Save As only what went into the named file leaves the scratch
- Save As stores what stays in the scratch before it reports the new path, because the caller unmounts this canvas on that report

State:
- The scratch canvas lives in component state and, 500 ms after the last change, in local storage
- A ref holds the drawing as last set, which may be ahead of the rendered state; every store writes from it
- A ref holds the canvas and stored text this tab last synced; a write that storage refuses leaves it unchanged, so the next save retries

Facts:
- Scratch writes are debounced because serializing the whole canvas into synchronous storage would stall drawing
- All tabs and projects share one scratch storage key with no channel between tabs: a tab sees another's drawing only when it saves a change of its own or is remounted
- In the tab merge this tab's version of an entity it changed or deleted wins, a PDF window's page included; inline canvases are merged entity by entity
- Save As uses the history replay instead, which keeps an entity changed since it was saved
- If the stored text is missing or no canvas, the tab writes its own drawing
- The legacy viewport field is no entity of the diff, so merge and replay carry it over separately
- When Save As fails, a taken name included, dialog, name and drawing stay and the reason is shown

## Directory

- [`src/frontend/features/editor/canvas/`](../canvas.md)

## Imports

- [`src/frontend/components/ui/SaveAsModal.tsx`](../../../components/ui/SaveAsModal.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../../contexts/TabContext.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](CanvasEditor.tsx.md)
- [`src/frontend/hooks/useAsyncAction.ts`](../../../hooks/useAsyncAction.ts.md)
- [`src/frontend/hooks/useEventListener.ts`](../../../hooks/useEventListener.ts.md)
- [`src/frontend/hooks/useModeLabel.ts`](../../../hooks/useModeLabel.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](../../../lib/domain/canvasDocument.ts.md)
- [`src/frontend/lib/storage.ts`](../../../lib/storage.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/LazyCanvas.ts`](LazyCanvas.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CanvasWorkspace`](#interface-CanvasWorkspace) | function | ×0 | ×0 |  | `src/frontend/features/editor/canvas/CanvasWorkspace.tsx:87-169` |

<a id="interface-CanvasWorkspace"></a>

**`CanvasWorkspace`** · `src/frontend/features/editor/canvas/CanvasWorkspace.tsx:87-169` · function · ×0 files · ×0 uses

```tsx
export function CanvasWorkspace({ slug, onCreated, onModeLabel }: CanvasWorkspaceProps)
```
