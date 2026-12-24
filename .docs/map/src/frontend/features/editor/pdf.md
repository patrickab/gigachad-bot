# `src/frontend/features/editor/pdf`

?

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
| [`pdfInk.ts`](pdf/pdfInk.ts.md)                                 | Coordinates of PDF annotations: which page a stroke belongs to and where on that page |

## Imports from

- [`src/frontend/components/content/`](../../components/content.md)
- [`src/frontend/components/ui/`](../../components/ui.md)
- [`src/frontend/contexts/`](../../contexts.md)
- [`src/frontend/features/editor/`](../editor.md)
- [`src/frontend/features/editor/canvas/`](canvas.md)
- [`src/frontend/features/editor/canvas/ink/`](canvas/ink.md)
- [`src/frontend/features/navigation/`](../navigation.md)
- [`src/frontend/hooks/`](../../hooks.md)
- [`src/frontend/lib/`](../../lib.md)
- [`src/frontend/lib/client/`](../../lib/client.md)
- [`src/frontend/lib/domain/`](../../lib/domain.md)

## Imported by

- [`src/frontend/app/_components/`](../../app/_components.md)
- [`src/frontend/features/editor/canvas/attachments/`](canvas/attachments.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LazyAnnotatedPdfViewer`](pdf/LazyAnnotatedPdfViewer.ts.md#interface-LazyAnnotatedPdfViewer) | constant | ×2 | ×2 | Own module, like LazyPdfViewer: a static import would pull react-pdf and pdf.js into every importer's bundle. | `src/frontend/features/editor/pdf/LazyAnnotatedPdfViewer.ts:6-9` |
| [`LazyPdfAssistant`](pdf/LazyPdfAssistant.ts.md#interface-LazyPdfAssistant) | constant | ×1 | ×2 | Own module, like LazyAnnotatedPdfViewer: a static import would put the PDF assistant and its chat in the start page's… | `src/frontend/features/editor/pdf/LazyPdfAssistant.ts:6-9` |

**`LazyAnnotatedPdfViewer`** · `src/frontend/features/editor/pdf/LazyAnnotatedPdfViewer.ts:6-9` · constant · ×2 files · ×2 uses

```ts
export const LazyAnnotatedPdfViewer
```

Own module, like LazyPdfViewer: a static import would pull react-pdf and pdf.js into every importer's bundle.

**`LazyPdfAssistant`** · `src/frontend/features/editor/pdf/LazyPdfAssistant.ts:6-9` · constant · ×1 files · ×2 uses

```ts
export const LazyPdfAssistant
```

Own module, like LazyAnnotatedPdfViewer: a static import would put the PDF assistant and its chat in the start page's bundle.
