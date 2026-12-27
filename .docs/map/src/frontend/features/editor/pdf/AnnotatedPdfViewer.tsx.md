# `src/frontend/features/editor/pdf/AnnotatedPdfViewer.tsx`

PDF viewer to draw and highlight on, with annotations shared by all copies of a PDF and an annotated download

Puts an ink layer over the plain PDF viewer. The annotations are stored as a collaborative canvas document of their own, so the PDF file is never changed; only the download draws them into a copy.

Consumes:
- A key from the backend naming the annotation document of a PDF, the same for every copy of it
- The collaborative canvas and its history for storing, syncing and undoing strokes
- The top bar's `pdf` slot for the drawing tools

Provides:
- PDF display that still works without ink when the annotations are unavailable
- Pen, highlighter and eraser over the pages; strokes in the margin belong to the nearest page unless clipped to the pages

Invariants:
- The ink component stays memoized: publishing the page overlay re-renders its host, which must not re-render it in turn
- Pointer handlers read the settings through a ref, because re-binding them in the middle of a stroke would lose the gesture
- Each sample is mapped against the page's current rectangle, since the page can scroll under a held pointer

State:
- Strokes live in the shared canvas document; the stroke being drawn is written straight to an SVG path and committed when the pointer is released

Facts:
- The PDF loads in parallel with the annotation key; nothing can be drawn before the annotations have loaded
- Without a tool selected, the host's pen, if given, sets the ink of a stylus
- A hovering stylus turns off touch scrolling so that its strokes do not move the page; it returns when the stylus leaves
- Undo keys and Escape act only where the top bar has the slot, so a canvas that embeds the viewer keeps its own
- The 'not saved' warning appears only in the top bar, so an embedded viewer does not show it
- The PDF writing library is loaded on the first download only

## Directory

- [`src/frontend/features/editor/pdf/`](../pdf.md)

## Imports

- [`src/frontend/components/content/PdfViewer.tsx`](../../../components/content/PdfViewer.tsx.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../../components/ui/IconButton.tsx.md)
- [`src/frontend/components/ui/ToolbarButtons.tsx`](../../../components/ui/ToolbarButtons.tsx.md)
- [`src/frontend/components/ui/top-bar/TopBarSlots.tsx`](../../../components/ui/top-bar/TopBarSlots.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../../contexts/TabContext.tsx.md)
- [`src/frontend/features/editor/canvas/ink/InkTools.tsx`](../canvas/ink/InkTools.tsx.md)
- [`src/frontend/features/editor/canvas/ink/canvasInk.ts`](../canvas/ink/canvasInk.ts.md)
- [`src/frontend/features/editor/canvas/useCanvasHistory.ts`](../canvas/useCanvasHistory.ts.md)
- [`src/frontend/features/editor/canvas/useCollaborativeCanvas.ts`](../canvas/useCollaborativeCanvas.ts.md)
- [`src/frontend/features/editor/pdf/annotatedPdfExport.ts`](annotatedPdfExport.ts.md)
- [`src/frontend/features/editor/pdf/pdfInk.css`](pdfInk.css.md)
- [`src/frontend/features/editor/pdf/pdfInk.ts`](pdfInk.ts.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/hooks/useLoaded.ts`](../../../hooks/useLoaded.ts.md)
- [`src/frontend/hooks/useUndoRedoKeys.ts`](../../../hooks/useUndoRedoKeys.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](../../../lib/domain/canvasDocument.ts.md)
- [`src/frontend/lib/download.ts`](../../../lib/download.ts.md)
- [`src/frontend/lib/drawing.ts`](../../../lib/drawing.ts.md)
- [`src/frontend/lib/perf/index.ts`](../../../lib/perf/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/pdf/LazyAnnotatedPdfViewer.ts`](LazyAnnotatedPdfViewer.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AnnotatedPdfViewer`](#interface-AnnotatedPdfViewer) | function | ×0 | ×0 | PDF viewer with ink and highlighter annotations, shared by every copy of the same PDF. Falls back to the plain viewer… | `src/frontend/features/editor/pdf/AnnotatedPdfViewer.tsx:46-60` |

<a id="interface-AnnotatedPdfViewer"></a>

**`AnnotatedPdfViewer`** · `src/frontend/features/editor/pdf/AnnotatedPdfViewer.tsx:46-60` · function · ×0 files · ×0 uses

```tsx
export function AnnotatedPdfViewer({ path, pen, clipToPages = false, ...viewerProps }: AnnotatedPdfViewerProps)
```

PDF viewer with ink and highlighter annotations, shared by every copy of the same PDF. Falls back to the plain viewer when annotations are unavailable.
