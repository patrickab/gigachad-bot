# `src/frontend/components/content/LazyPdfViewer.tsx`

Loads the PDF viewer and the PDF page preview on demand, in the browser only.

The PDF libraries are kept out of the server bundle and out of pages that show no PDF. Surfaces that are not loaded on demand themselves import from here instead of from the viewer itself; the annotated PDF viewer, which is loaded lazily as a whole, imports the viewer directly, and the presentation window draws its PDF without it.

Consumes:
- Next.js dynamic imports with server rendering turned off
- The address of pdf.js's worker, to fetch it ahead

Provides:
- Lazily loaded versions of the scrolling viewer and of the stacked page preview
- A preload, for a host that knows a PDF is coming: it loads the viewer's code and fetches the worker into the HTTP cache

Invariants:
- Code that is not itself loaded on demand must not statically import the viewer or the page preview: one static import pulls react-pdf and pdf.js into that importer's server bundle

State:
- The preloaded viewer component, one per page load

Facts:
- It is a separate module on purpose; re-exporting the lazy version from the viewer's own file would defeat the code split
- A preloaded viewer is rendered directly, not through the dynamic wrapper: React reveals a suspended component 300 ms late even when its code is there
- Which of the two a viewer instance renders is fixed at its mount, as switching the component would remount the document
- A failed preload is ignored; the viewer loads the code again when rendered

## Directory

- [`src/frontend/components/content/`](../content.md)

## Imports

- [`src/frontend/components/content/PdfViewer.tsx`](PdfViewer.tsx.md)
- [`src/frontend/components/content/pdf/PdfPages.tsx`](pdf/PdfPages.tsx.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)

## Imported by

- [`src/frontend/features/conversation/preview/AttachmentHoverCard.tsx`](../../features/conversation/preview/AttachmentHoverCard.tsx.md)
- [`src/frontend/features/conversation/preview/AttachmentView.tsx`](../../features/conversation/preview/AttachmentView.tsx.md)
- [`src/frontend/features/editor/RawFileView.tsx`](../../features/editor/RawFileView.tsx.md)
- [`src/frontend/features/latex/LatexPdfPane.tsx`](../../features/latex/LatexPdfPane.tsx.md)
- [`src/frontend/features/mobile/files/PdfFileView.tsx`](../../features/mobile/files/PdfFileView.tsx.md)
- [`src/frontend/features/mobile/workbench/DocumentScreen.tsx`](../../features/mobile/workbench/DocumentScreen.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LazyPdfViewer`](#interface-LazyPdfViewer) | function | ×4 | ×4 |  | `src/frontend/components/content/LazyPdfViewer.tsx:24-29` |
| [`LazyPdfPages`](#interface-LazyPdfPages) | constant | ×1 | ×1 |  | `src/frontend/components/content/LazyPdfViewer.tsx:31-34` |
| [`preloadPdfViewer`](#interface-preloadPdfViewer) | function | ×1 | ×1 | Loads the viewer's code and fills the HTTP cache with pdf.js's worker. What fails here is loaded again by the viewer. | `src/frontend/components/content/LazyPdfViewer.tsx:17-22` |

<a id="interface-LazyPdfViewer"></a>

**`LazyPdfViewer`** · `src/frontend/components/content/LazyPdfViewer.tsx:24-29` · function · ×4 files · ×4 uses

```tsx
export function LazyPdfViewer(props: ComponentProps<typeof PdfViewer>)
```

<a id="interface-LazyPdfPages"></a>

**`LazyPdfPages`** · `src/frontend/components/content/LazyPdfViewer.tsx:31-34` · constant · ×1 files · ×1 uses

```tsx
export const LazyPdfPages
```

<a id="interface-preloadPdfViewer"></a>

**`preloadPdfViewer`** · `src/frontend/components/content/LazyPdfViewer.tsx:17-22` · function · ×1 files · ×1 uses

```tsx
export function preloadPdfViewer(): void
```

Loads the viewer's code and fills the HTTP cache with pdf.js's worker. What fails here is loaded again by the viewer.
