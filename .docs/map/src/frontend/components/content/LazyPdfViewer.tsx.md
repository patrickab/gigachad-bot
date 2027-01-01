# `src/frontend/components/content/LazyPdfViewer.tsx`

Loads the PDF viewer and the PDF page preview on demand, in the browser only.

The PDF libraries are kept out of the server bundle and out of pages that show no PDF. Surfaces that are not loaded on demand themselves import from here instead of from the viewer itself; the annotated PDF viewer, which is loaded lazily as a whole, imports the viewer directly, and the presentation window draws its PDF without it.

Consumes:
- The `lazyView` hook for the viewer and Next.js dynamic imports without server rendering for the page preview
- The address of pdf.js's worker, to fetch it ahead

Provides:
- Lazily loaded versions of the scrolling viewer and of the stacked page preview
- A preload, for a host that knows a PDF is coming: it loads the viewer's code and fetches the worker into the HTTP cache

Invariants:
- Code that is not itself loaded on demand must not statically import the viewer or the page preview: one static import pulls react-pdf and pdf.js into that importer's server bundle

State:
- The running or finished worker download, one per page load; a failed one is forgotten, so the next preload fetches again

Facts:
- It is a separate module on purpose; re-exporting the lazy version from the viewer's own file would defeat the code split
- The viewer goes through `lazyView` and not `next/dynamic`: React reveals suspended content 300 ms late even when its code is there
- The worker is fetched only once because it is served `no-cache`, so every further fetch would ask the server again
- The worker's answer is read to the end, else it may not be cached

## Directory

- [`src/frontend/components/content/`](../content.md)

## Imports

- [`src/frontend/components/content/PdfViewer.tsx`](PdfViewer.tsx.md)
- [`src/frontend/components/content/pdf/PdfPages.tsx`](pdf/PdfPages.tsx.md)
- [`src/frontend/hooks/lazyView.tsx`](../../hooks/lazyView.tsx.md)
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
| [`LazyPdfViewer`](#interface-LazyPdfViewer) | constant | ×4 | ×4 | Import both only from here: one static import puts react-pdf and pdf.js back into the importer's bundle | `src/frontend/components/content/LazyPdfViewer.tsx:10` |
| [`LazyPdfPages`](#interface-LazyPdfPages) | constant | ×1 | ×1 |  | `src/frontend/components/content/LazyPdfViewer.tsx:28-31` |
| [`preloadPdfViewer`](#interface-preloadPdfViewer) | function | ×1 | ×1 | Loads the viewer's code and fills the HTTP cache with pdf.js's worker. What fails here is loaded again by the viewer. | `src/frontend/components/content/LazyPdfViewer.tsx:22-26` |

<a id="interface-LazyPdfViewer"></a>

**`LazyPdfViewer`** · `src/frontend/components/content/LazyPdfViewer.tsx:10` · constant · ×4 files · ×4 uses

```tsx
export const LazyPdfViewer
```

Import both only from here: one static import puts react-pdf and pdf.js back into the importer's bundle

<a id="interface-LazyPdfPages"></a>

**`LazyPdfPages`** · `src/frontend/components/content/LazyPdfViewer.tsx:28-31` · constant · ×1 files · ×1 uses

```tsx
export const LazyPdfPages
```

<a id="interface-preloadPdfViewer"></a>

**`preloadPdfViewer`** · `src/frontend/components/content/LazyPdfViewer.tsx:22-26` · function · ×1 files · ×1 uses

```tsx
export function preloadPdfViewer(): void
```

Loads the viewer's code and fills the HTTP cache with pdf.js's worker. What fails here is loaded again by the viewer.
