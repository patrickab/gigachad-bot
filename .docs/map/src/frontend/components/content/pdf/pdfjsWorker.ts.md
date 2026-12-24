# `src/frontend/components/content/pdf/pdfjsWorker.ts`

Tells the PDF library where to load its background worker script from.

Consumes:
- The worker file in `public/`, which `next.config.mjs` copies there

Provides:
- A configured pdf.js for every component that shows a PDF

Invariants:
- It must be imported, for its side effect, before any react-pdf document renders

## Directory

- [`src/frontend/components/content/pdf/`](../pdf.md)

## Imports

- [`src/frontend/lib/paths.ts`](../../../lib/paths.ts.md)

## Imported by

- [`src/frontend/components/content/PdfViewer.tsx`](../PdfViewer.tsx.md)
- [`src/frontend/components/content/pdf/PdfPages.tsx`](PdfPages.tsx.md)
- [`src/frontend/features/latex/present/PresentationWindow.tsx`](../../../features/latex/present/PresentationWindow.tsx.md)
