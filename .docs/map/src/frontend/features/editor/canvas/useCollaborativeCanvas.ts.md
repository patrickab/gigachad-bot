# `src/frontend/features/editor/canvas/useCollaborativeCanvas.ts`

?

## Directory

- [`src/frontend/features/editor/canvas/`](../canvas.md)

## Imports

- [`src/frontend/lib/backend/api/index.ts`](../../../lib/backend/api/index.ts.md)
- [`src/frontend/lib/backend/canvasStream.ts`](../../../lib/backend/canvasStream.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](../../../lib/domain/canvasDocument.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasDocumentEditor.tsx`](CanvasDocumentEditor.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](CanvasEditor.tsx.md)
- [`src/frontend/features/editor/pdf/AnnotatedPdfViewer.tsx`](../pdf/AnnotatedPdfViewer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useCollaborativeCanvas`](#interface-useCollaborativeCanvas) | function | ×3 | ×3 | Server-sequenced collaboration for one `.canvas` document. POSTs only acknowledge the revision holding a batch; the… | `src/frontend/features/editor/canvas/useCollaborativeCanvas.ts:86-231` |
| [`CollaborativeCanvas`](#interface-CollaborativeCanvas) | interface | ×0 | ×0 |  | `src/frontend/features/editor/canvas/useCollaborativeCanvas.ts:13-19` |

<a id="interface-useCollaborativeCanvas"></a>

**`useCollaborativeCanvas`** · `src/frontend/features/editor/canvas/useCollaborativeCanvas.ts:86-231` · function · ×3 files · ×3 uses

```ts
export function useCollaborativeCanvas(endpoint: CanvasEndpoint): CollaborativeCanvas
```

Server-sequenced collaboration for one `.canvas` document. POSTs only acknowledge
the revision holding a batch; the gapless stream is the single source of content.

<a id="interface-CollaborativeCanvas"></a>

**`CollaborativeCanvas`** · `src/frontend/features/editor/canvas/useCollaborativeCanvas.ts:13-19` · interface · ×0 files · ×0 uses

```ts
export interface CollaborativeCanvas
```
