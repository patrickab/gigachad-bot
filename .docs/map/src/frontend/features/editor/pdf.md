# `src/frontend/features/editor/pdf`

?

## Parent

- [`src/frontend/features/editor/`](../editor.md)

## Contents

| Name                                                            | Description |
| --------------------------------------------------------------- | --- |
| [`AnnotatedPdfViewer.tsx`](pdf/AnnotatedPdfViewer.tsx.md)       | PDF viewer with ink and highlighter annotations shared by every copy of the PDF, and the annotated PDF download. |
| [`LazyAnnotatedPdfViewer.ts`](pdf/LazyAnnotatedPdfViewer.ts.md) | ? |
| [`LazyPdfAssistant.ts`](pdf/LazyPdfAssistant.ts.md)             | ? |
| [`PdfAssistant.tsx`](pdf/PdfAssistant.tsx.md)                   | The PDF assistant: MinerU text extraction (polled until done), selection cards and the side chat of a PDF. |
| [`annotatedPdfExport.ts`](pdf/annotatedPdfExport.ts.md)         | Bakes PDF annotation ink into the PDF's pages as vector paths, for the annotated PDF download. |
| [`pdfInk.ts`](pdf/pdfInk.ts.md)                                 | ? |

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
