# `src/frontend/features/editor/pdf/AnnotatedPdfViewer.tsx`

PDF viewer with ink and highlighter annotations shared by every copy of the PDF, and the annotated PDF download.

## Directory

- [`src/frontend/features/editor/pdf/`](../pdf.md)

## Imports

- [`src/frontend/components/content/PdfViewer.tsx`](../../../components/content/PdfViewer.tsx.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../../components/ui/IconButton.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../../contexts/TabContext.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasToolbar.tsx`](../canvas/CanvasToolbar.tsx.md)
- [`src/frontend/features/editor/canvas/ink/canvasInk.ts`](../canvas/ink/canvasInk.ts.md)
- [`src/frontend/features/editor/canvas/useCanvasHistory.ts`](../canvas/useCanvasHistory.ts.md)
- [`src/frontend/features/editor/canvas/useCollaborativeCanvas.ts`](../canvas/useCollaborativeCanvas.ts.md)
- [`src/frontend/features/editor/pdf/annotatedPdfExport.ts`](annotatedPdfExport.ts.md)
- [`src/frontend/features/editor/pdf/pdfInk.ts`](pdfInk.ts.md)
- [`src/frontend/features/navigation/TopBarSlots.tsx`](../../navigation/TopBarSlots.tsx.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/hooks/useLoaded.ts`](../../../hooks/useLoaded.ts.md)
- [`src/frontend/hooks/useUndoRedoKeys.ts`](../../../hooks/useUndoRedoKeys.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](../../../lib/domain/canvasDocument.ts.md)
- [`src/frontend/lib/download.ts`](../../../lib/download.ts.md)
- [`src/frontend/lib/drawing.ts`](../../../lib/drawing.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/pdf/LazyAnnotatedPdfViewer.ts`](LazyAnnotatedPdfViewer.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AnnotatedPdfViewer`](#interface-AnnotatedPdfViewer) | function | ×0 | ×0 | PDF viewer with ink and highlighter annotations, shared by every copy of the same PDF. Falls back to the plain viewer… | `src/frontend/features/editor/pdf/AnnotatedPdfViewer.tsx:43-56` |

<a id="interface-AnnotatedPdfViewer"></a>

**`AnnotatedPdfViewer`** · `src/frontend/features/editor/pdf/AnnotatedPdfViewer.tsx:43-56` · function · ×0 files · ×0 uses

```tsx
export function AnnotatedPdfViewer({ path, pen, clipToPages = false, ...viewerProps }: AnnotatedPdfViewerProps)
```

PDF viewer with ink and highlighter annotations, shared by every copy of the same PDF. Falls back to the plain viewer when annotations are unavailable.
