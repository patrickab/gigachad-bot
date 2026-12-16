# `src/frontend/features/editor/canvas/useCanvasHistory.ts`

?

## Directory

- [`src/frontend/features/editor/canvas/`](../canvas.md)

## Imports

- [`src/frontend/lib/domain/canvasDocument.ts`](../../../lib/domain/canvasDocument.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](CanvasEditor.tsx.md)
- [`src/frontend/features/editor/pdf/AnnotatedPdfViewer.tsx`](../pdf/AnnotatedPdfViewer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useCanvasHistory`](#interface-useCanvasHistory) | function | ×2 | ×2 | Undo/redo for one canvas, one entry per local gesture: the doc before it and its latest write. Travelling diffs the two… | `src/frontend/features/editor/canvas/useCanvasHistory.ts:19-95` |

<a id="interface-useCanvasHistory"></a>

**`useCanvasHistory`** · `src/frontend/features/editor/canvas/useCanvasHistory.ts:19-95` · function · ×2 files · ×2 uses

```ts
export function useCanvasHistory(doc: CanvasDocument, onChange: (doc: CanvasDocument) => void)
```

Undo/redo for one canvas, one entry per local gesture: the doc before it and its latest write.
Travelling diffs the two and replays only that delta against the live document, so remote
entities (and later remote edits) stay intact — and a drag costs nothing extra per pointermove.
`undo` and `redo` return whether they travelled.
