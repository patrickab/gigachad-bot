# `src/frontend/features/editor/pdf`

Working with PDFs: drawing and highlighting on the pages, and an AI assistant that answers questions about them.

Two independent parts add to the app's plain PDF viewer: one lets a person write on the pages, the other lets them ask a model about the document. The PDF file itself is never changed.

The annotating viewer asks the backend for the key of the PDF's annotation document, which all copies of that PDF share, and stores strokes there as a live-synced canvas document. `pdfInk.ts` places each stroke on its page independent of zoom, and `annotatedPdfExport.ts` draws the strokes into a copy when the user downloads it. When the annotations are unavailable, the PDF still shows without ink. The assistant waits for the Markdown text the backend extracts from the PDF and sends the whole of it along with every turn of its built-in chat or question about a selected passage; a chat the caller puts in place of the built-in one does not get the text from here, and the built-in chat is not stored.

## Boundaries

- Code outside loads the viewer and the assistant through their lazy-loading modules, so PDF libraries and chat code stay out of other bundles
- Ink rules, history and live sync come from the drawing canvas; they are not reimplemented here

## Where to change

- Change how annotations look or land in the downloaded PDF: `src/frontend/features/editor/pdf/annotatedPdfExport.ts`, `src/frontend/features/editor/pdf/pdfInk.ts`
- Change what the assistant knows about the PDF or how it is asked: `src/frontend/features/editor/pdf/PdfAssistant.tsx`
- Change pen, highlighter or eraser behaviour on PDF pages: `src/frontend/features/editor/pdf/AnnotatedPdfViewer.tsx`

## Parent

- [`src/frontend/features/editor/`](../editor.md)

## Contents

| Name                                                            | Description |
| --------------------------------------------------------------- | --- |
| [`AnnotatedPdfViewer.tsx`](pdf/AnnotatedPdfViewer.tsx.md)       | PDF viewer to draw and highlight on, with annotations shared by all copies of a PDF and an annotated download |
| [`LazyAnnotatedPdfViewer.ts`](pdf/LazyAnnotatedPdfViewer.ts.md) | Loads the annotatable PDF viewer on demand, in the browser only |
| [`LazyPdfAssistant.ts`](pdf/LazyPdfAssistant.ts.md)             | Loads the PDF assistant on demand, in the browser only |
| [`PdfAssistant.tsx`](pdf/PdfAssistant.tsx.md)                   | Adds an AI assistant to a PDF: a side chat, questions about selected text, and the extracted text view |
| [`annotatedPdfExport.ts`](pdf/annotatedPdfExport.ts.md)         | Draws the annotations of a PDF into its pages as vector shapes, for the annotated download |
| [`pdfInk.css`](pdf/pdfInk.css.md)                               | Annotation ink over PDF pages (AnnotatedPdfViewer). The highlighter's blend is `.ink-highlight` in `app/globals.css`.… |
| [`pdfInk.ts`](pdf/pdfInk.ts.md)                                 | Coordinates of PDF annotations: which page a stroke belongs to and where on that page |

## Imports from

- [`src/frontend/components/content/`](../../components/content.md)
- [`src/frontend/components/content/passages/`](../../components/content/passages.md)
- [`src/frontend/components/content/pdf/`](../../components/content/pdf.md)
- [`src/frontend/components/ui/`](../../components/ui.md)
- [`src/frontend/components/ui/top-bar/`](../../components/ui/top-bar.md)
- [`src/frontend/contexts/`](../../contexts.md)
- [`src/frontend/features/editor/`](../editor.md)
- [`src/frontend/features/editor/canvas/`](canvas.md)
- [`src/frontend/features/editor/canvas/ink/`](canvas/ink.md)
- [`src/frontend/hooks/`](../../hooks.md)
- [`src/frontend/lib/`](../../lib.md)
- [`src/frontend/lib/client/`](../../lib/client.md)
- [`src/frontend/lib/domain/`](../../lib/domain.md)
- [`src/frontend/lib/perf/`](../../lib/perf.md)

## Imported by

- [`src/frontend/app/_components/`](../../app/_components.md)
- [`src/frontend/features/editor/`](../editor.md)
- [`src/frontend/features/editor/canvas/attachments/`](canvas/attachments.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LazyAnnotatedPdfViewer`](pdf/LazyAnnotatedPdfViewer.ts.md#interface-LazyAnnotatedPdfViewer) | constant | ×3 | ×3 | Own module, like LazyPdfViewer: a static import would pull react-pdf and pdf.js into every importer's bundle. | `src/frontend/features/editor/pdf/LazyAnnotatedPdfViewer.ts:6-9` |
| [`LazyPdfAssistant`](pdf/LazyPdfAssistant.ts.md#interface-LazyPdfAssistant) | constant | ×1 | ×2 | Own module, like LazyAnnotatedPdfViewer: a static import would put the PDF assistant and its chat in the start page's… | `src/frontend/features/editor/pdf/LazyPdfAssistant.ts:6-9` |

**`LazyAnnotatedPdfViewer`** · `src/frontend/features/editor/pdf/LazyAnnotatedPdfViewer.ts:6-9` · constant · ×3 files · ×3 uses

```ts
export const LazyAnnotatedPdfViewer
```

Own module, like LazyPdfViewer: a static import would pull react-pdf and pdf.js into every importer's bundle.

**`LazyPdfAssistant`** · `src/frontend/features/editor/pdf/LazyPdfAssistant.ts:6-9` · constant · ×1 files · ×2 uses

```ts
export const LazyPdfAssistant
```

Own module, like LazyAnnotatedPdfViewer: a static import would put the PDF assistant and its chat in the start page's bundle.
