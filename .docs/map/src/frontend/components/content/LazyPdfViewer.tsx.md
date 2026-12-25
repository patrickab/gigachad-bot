# `src/frontend/components/content/LazyPdfViewer.tsx`

Loads the PDF viewer and the PDF page preview on demand, in the browser only.

The PDF libraries are kept out of the server bundle and out of pages that show no PDF. Surfaces that are not loaded on demand themselves import from here instead of from the viewer itself; the annotated PDF viewer, which is loaded lazily as a whole, imports the viewer directly, and the presentation window draws its PDF without it.

Consumes:
- Next.js dynamic imports with server rendering turned off

Provides:
- Lazily loaded versions of the scrolling viewer and of the stacked page preview

Invariants:
- Code that is not itself loaded on demand must not statically import the viewer or the page preview: one static import pulls react-pdf and pdf.js into that importer's server bundle

Facts:
- It is a separate module on purpose; re-exporting the lazy version from the viewer's own file would defeat the code split

## Directory

- [`src/frontend/components/content/`](../content.md)

## Imports

- [`src/frontend/components/content/PdfViewer.tsx`](PdfViewer.tsx.md)
- [`src/frontend/components/content/pdf/PdfPages.tsx`](pdf/PdfPages.tsx.md)

## Imported by

- [`src/frontend/features/conversation/preview/AttachmentHoverCard.tsx`](../../features/conversation/preview/AttachmentHoverCard.tsx.md)
- [`src/frontend/features/conversation/preview/AttachmentView.tsx`](../../features/conversation/preview/AttachmentView.tsx.md)
- [`src/frontend/features/editor/RawFileView.tsx`](../../features/editor/RawFileView.tsx.md)
- [`src/frontend/features/latex/LatexPdfPane.tsx`](../../features/latex/LatexPdfPane.tsx.md)
- [`src/frontend/features/mobile/files/PdfFileView.tsx`](../../features/mobile/files/PdfFileView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LazyPdfViewer`](#interface-LazyPdfViewer) | constant | ×4 | ×4 | The single lazy entry point into PdfViewer and PdfPages. It lives in its own module on purpose: a dynamic import is… | `src/frontend/components/content/LazyPdfViewer.tsx:10-13` |
| [`LazyPdfPages`](#interface-LazyPdfPages) | constant | ×1 | ×1 |  | `src/frontend/components/content/LazyPdfViewer.tsx:15-18` |

<a id="interface-LazyPdfViewer"></a>

**`LazyPdfViewer`** · `src/frontend/components/content/LazyPdfViewer.tsx:10-13` · constant · ×4 files · ×4 uses

```tsx
export const LazyPdfViewer
```

The single lazy entry point into PdfViewer and PdfPages. It lives in its own
module on purpose: a dynamic import is only code-split and client-only while
nothing static pulls the target module in, so re-exporting this from
PdfViewer.tsx itself would drag react-pdf and pdf.js into every importer's
server bundle.

<a id="interface-LazyPdfPages"></a>

**`LazyPdfPages`** · `src/frontend/components/content/LazyPdfViewer.tsx:15-18` · constant · ×1 files · ×1 uses

```tsx
export const LazyPdfPages
```
