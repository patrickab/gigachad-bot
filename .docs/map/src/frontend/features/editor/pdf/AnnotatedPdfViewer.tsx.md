# `src/frontend/features/editor/pdf/AnnotatedPdfViewer.tsx`

PDF viewer to draw and highlight on, with annotations shared by all copies of a PDF and an annotated download

Puts an ink layer over the plain PDF viewer and reloads the PDF when its file changes. The annotations are stored as a collaborative canvas document of their own, so the PDF file is never changed; only the download draws them into a copy.

Consumes:
- A key from the backend naming the annotation document of the file's current content, the same for every copy of the PDF
- The collaborative canvas and its history for storing, syncing and undoing strokes
- File change notices for the shown path
- The plain viewer's keeping of zoom and scroll position when the url changes under one document key
- The top bar's `pdf` slot for the drawing tools

Provides:
- PDF display that still works without ink when the annotations are unavailable, with a notice and Retry over the pages
- A changed file is shown anew, with the annotations of its new content
- For a share link's guest the file is not followed and a failed annotation lookup shows no notice
- Pen, highlighter and eraser over the pages; strokes in the margin belong to the nearest page unless clipped to the pages

Invariants:
- The ink component stays memoized: publishing the page overlay re-renders its host, which must not re-render it in turn
- The ink component is keyed by the annotation key, so undo cannot bring one content's ink into another's
- A failed key lookup drops the previous key: ink drawn on changed content would be stored with the old one
- Pointer handlers read the settings through a ref, because re-binding them in the middle of a stroke would lose the gesture
- Each sample is mapped against the page element found anew, since a page scrolls under a held pointer and a changed file replaces its element
- Page lookups skip `inert` pages: a changed file's pages load hidden beside the shown ones

State:
- Strokes live in the shared canvas document; the stroke being drawn is written straight to an SVG path and committed when the pointer is released
- The last key lookup and the version in the PDF's url, in component state

Facts:
- Each change notice runs a new key lookup; the url's version, which reloads the PDF, rises only when a lookup answers another key or fails after the first one
- The PDF loads in parallel with the annotation key; nothing can be drawn before the annotations have loaded
- Without a tool selected, the host's pen, if given, sets the ink of a stylus
- A hovering stylus turns off touch scrolling so that its strokes do not move the page; it returns when the stylus leaves
- Undo keys and Escape act only where the top bar has the slot, so a canvas that embeds the viewer keeps its own
- The 'not saved' warning after annotations loaded appears only in the top bar, so an embedded viewer does not show it
- The PDF writing library is loaded on the first download only

## Directory

- [`src/frontend/features/editor/pdf/`](../pdf.md)

## Imports

- [`src/frontend/components/content/PdfViewer.tsx`](../../../components/content/PdfViewer.tsx.md)
- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../../components/ui/DocumentLoadState.tsx.md)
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
- [`src/frontend/hooks/useFollowFiles.ts`](../../../hooks/useFollowFiles.ts.md)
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
| [`AnnotatedPdfViewer`](#interface-AnnotatedPdfViewer) | function | ×0 | ×0 |  | `src/frontend/features/editor/pdf/AnnotatedPdfViewer.tsx:80-97` |

<a id="interface-AnnotatedPdfViewer"></a>

**`AnnotatedPdfViewer`** · `src/frontend/features/editor/pdf/AnnotatedPdfViewer.tsx:80-97` · function · ×0 files · ×0 uses

```tsx
export function AnnotatedPdfViewer({ path, pen, clipToPages = false, isGuest = false, ...viewerProps }: AnnotatedPdfViewerProps)
```
