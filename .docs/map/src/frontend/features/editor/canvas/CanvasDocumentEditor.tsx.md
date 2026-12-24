# `src/frontend/features/editor/canvas/CanvasDocumentEditor.tsx`

Full-screen editor for a canvas stored in the database, synced live with other clients.

It wraps the canvas editor with loading, sync-failure and retry messages for a stored canvas. After local edits it also uploads a JPEG rendering of the canvas, the drawing image kept beside it.

Consumes:
- The canvas's collaboration, which owns loading, saving and retrying
- The drawing store, which takes the rendered JPEG under the canvas's base name with a .jpg ending

Provides:
- Keeps the canvas editable while sync is interrupted, with a notice and a manual retry
- A drawing JPEG refreshed one second after the last document change

Invariants:
- Only local edits may trigger the JPEG upload, otherwise every open client would render and upload it for each remote change

State:
- A ref marks whether local edits happened since the last JPEG upload

Facts:
- No code in the repository reads the stored drawing JPEG
- Each JPEG is drawn at twice the size of all content together, so its bitmap grows with the area the canvas covers and has no upper limit
- A canvas without strokes, texts or image frames uploads nothing, so an emptied canvas keeps its previous JPEG
- Failed JPEG uploads are dropped silently and are retried only after the next local edit
- The JPEG name carries no project, only the file's base name

## Directory

- [`src/frontend/features/editor/canvas/`](../canvas.md)

## Imports

- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/contexts/ProjectContext.tsx`](../../../contexts/ProjectContext.tsx.md)
- [`src/frontend/features/editor/TextDocumentEditor.tsx`](../TextDocumentEditor.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](CanvasEditor.tsx.md)
- [`src/frontend/features/editor/canvas/useCollaborativeCanvas.ts`](useCollaborativeCanvas.ts.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/hooks/useModeLabel.ts`](../../../hooks/useModeLabel.ts.md)
- [`src/frontend/lib/canvasExport.ts`](../../../lib/canvasExport.ts.md)
- [`src/frontend/lib/canvasRender.ts`](../../../lib/canvasRender.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](../../../lib/domain/canvasDocument.ts.md)
- [`src/frontend/lib/paths.ts`](../../../lib/paths.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/LazyCanvas.ts`](LazyCanvas.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CanvasDocumentEditor`](#interface-CanvasDocumentEditor) | function | ×0 | ×0 | Database canvas: the collaboration hook owns loading and saving. | `src/frontend/features/editor/canvas/CanvasDocumentEditor.tsx:19-72` |

<a id="interface-CanvasDocumentEditor"></a>

**`CanvasDocumentEditor`** · `src/frontend/features/editor/canvas/CanvasDocumentEditor.tsx:19-72` · function · ×0 files · ×0 uses

```tsx
export function CanvasDocumentEditor({ path, slug, onClose, onModeLabel }: DocumentEditorProps)
```

Database canvas: the collaboration hook owns loading and saving.
