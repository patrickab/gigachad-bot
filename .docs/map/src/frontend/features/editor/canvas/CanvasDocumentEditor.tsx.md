# `src/frontend/features/editor/canvas/CanvasDocumentEditor.tsx`

Full-screen editor for a canvas stored in the database, synced live with other clients.

It places the collaboration-bound canvas editor over the whole tab and adds what only a full-screen document has: closing with Escape and its own load failure message.

Consumes:
- The collaboration-bound editor of `CanvasEditor.tsx`, which owns loading, saving, retrying and the notice for edits that are not stored

Provides:
- A failed load says that the stored content was left untouched

## Directory

- [`src/frontend/features/editor/canvas/`](../canvas.md)

## Imports

- [`src/frontend/features/editor/TextDocumentEditor.tsx`](../TextDocumentEditor.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](CanvasEditor.tsx.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/LazyCanvas.ts`](LazyCanvas.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CanvasDocumentEditor`](#interface-CanvasDocumentEditor) | function | ×0 | ×0 |  | `src/frontend/features/editor/canvas/CanvasDocumentEditor.tsx:9-22` |

<a id="interface-CanvasDocumentEditor"></a>

**`CanvasDocumentEditor`** · `src/frontend/features/editor/canvas/CanvasDocumentEditor.tsx:9-22` · function · ×0 files · ×0 uses

```tsx
export function CanvasDocumentEditor({ path, slug, onClose }: DocumentEditorProps)
```
