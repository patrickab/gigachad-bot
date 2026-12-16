# `src/frontend/components/content/pdf/PdfPages.tsx`

?

## Directory

- [`src/frontend/components/content/pdf/`](../pdf.md)

## Imports

- [`src/frontend/components/content/pdf/pdfjsWorker.ts`](pdfjsWorker.ts.md)

## Imported by

- [`src/frontend/components/content/LazyPdfViewer.tsx`](../LazyPdfViewer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PdfPages`](#interface-PdfPages) | function | ×0 | ×0 | Every page of a PDF stacked at `width` px, each at its own aspect ratio, without text or annotation layers.… | `src/frontend/components/content/pdf/PdfPages.tsx:8-28` |

<a id="interface-PdfPages"></a>

**`PdfPages`** · `src/frontend/components/content/pdf/PdfPages.tsx:8-28` · function · ×0 files · ×0 uses

```tsx
export function PdfPages({ url, width, onFirstPageAspect }: { url: string; width: number; onFirstPageAspect?: (ratio: number) => void })
```

Every page of a PDF stacked at `width` px, each at its own aspect ratio, without text or annotation layers. `onFirstPageAspect` gets page 1's height / width.
