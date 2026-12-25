# `src/frontend/components/content/pdf/PdfPages.tsx`

Shows all pages of a PDF stacked at a fixed width, for small read-only previews.

Consumes:
- A PDF address and a width in px

Provides:
- A plain preview without zoom, text selection or links, reporting page 1's height to width ratio
- The shared failure display when the PDF does not load

Invariants:
- It must only be imported through the lazy PDF entry point, or the PDF libraries land in the server bundle

Facts:
- Every page is drawn at once, so it does not suit long documents; the scrolling viewer draws only nearby pages

## Directory

- [`src/frontend/components/content/pdf/`](../pdf.md)

## Imports

- [`src/frontend/components/content/pdf/PdfLoadFailure.tsx`](PdfLoadFailure.tsx.md)
- [`src/frontend/components/content/pdf/pdf.css`](pdf.css.md)
- [`src/frontend/components/content/pdf/pdfjsWorker.ts`](pdfjsWorker.ts.md)

## Imported by

- [`src/frontend/components/content/LazyPdfViewer.tsx`](../LazyPdfViewer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PdfPages`](#interface-PdfPages) | function | ×0 | ×0 | Every page of a PDF stacked at `width` px, each at its own aspect ratio, without text or annotation layers.… | `src/frontend/components/content/pdf/PdfPages.tsx:11-32` |

<a id="interface-PdfPages"></a>

**`PdfPages`** · `src/frontend/components/content/pdf/PdfPages.tsx:11-32` · function · ×0 files · ×0 uses

```tsx
export function PdfPages({ url, width, onFirstPageAspect }: { url: string; width: number; onFirstPageAspect?: (ratio: number) => void })
```

Every page of a PDF stacked at `width` px, each at its own aspect ratio, without text or annotation layers. `onFirstPageAspect` gets page 1's height / width.
