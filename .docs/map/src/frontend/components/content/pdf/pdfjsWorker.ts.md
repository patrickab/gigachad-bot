# `src/frontend/components/content/pdf/pdfjsWorker.ts`

Tells the PDF library where to load its background worker and image decoders from.

Consumes:
- The worker file and the WebAssembly decoders in `public/`, which `next.config.mjs` copies there

Provides:
- A configured pdf.js for every component that shows a PDF
- The shared base options every PDF document element is created with

Invariants:
- It must be imported, for its side effect, before any react-pdf document renders
- The options object keeps one identity, because react-pdf reloads the document when it changes

## Directory

- [`src/frontend/components/content/pdf/`](../pdf.md)

## Imports

- [`src/frontend/lib/paths.ts`](../../../lib/paths.ts.md)

## Imported by

- [`src/frontend/components/content/PdfViewer.tsx`](../PdfViewer.tsx.md)
- [`src/frontend/components/content/pdf/PdfPages.tsx`](PdfPages.tsx.md)
- [`src/frontend/features/latex/present/PresentationWindow.tsx`](../../../features/latex/present/PresentationWindow.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PDF_OPTIONS`](#interface-PDF_OPTIONS) | constant | ×3 | ×3 | `options` of every react-pdf `Document`: one object, since a changed identity reloads the document. | `src/frontend/components/content/pdf/pdfjsWorker.ts:8` |

<a id="interface-PDF_OPTIONS"></a>

**`PDF_OPTIONS`** · `src/frontend/components/content/pdf/pdfjsWorker.ts:8` · constant · ×3 files · ×3 uses

```ts
export const PDF_OPTIONS
```

`options` of every react-pdf `Document`: one object, since a changed identity reloads the document.
