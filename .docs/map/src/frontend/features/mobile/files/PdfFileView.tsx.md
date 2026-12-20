# `src/frontend/features/mobile/files/PdfFileView.tsx`

The phone's view of a PDF file (contract mobile-ui): the shared pdf.js viewer at phone width, zoomed by pinch or by 44…

## Directory

- [`src/frontend/features/mobile/files/`](../files.md)

## Imports

- [`src/frontend/components/content/LazyPdfViewer.tsx`](../../../components/content/LazyPdfViewer.tsx.md)
- [`src/frontend/components/content/pdf/pdfLayout.ts`](../../../components/content/pdf/pdfLayout.ts.md)
- [`src/frontend/features/mobile/files/ViewControls.tsx`](ViewControls.tsx.md)
- [`src/frontend/hooks/useDebouncedValue.ts`](../../../hooks/useDebouncedValue.ts.md)
- [`src/frontend/hooks/useElementSize.ts`](../../../hooks/useElementSize.ts.md)
- [`src/frontend/hooks/useTwoFingerGesture.ts`](../../../hooks/useTwoFingerGesture.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/mobile/files/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PdfFileView`](#interface-PdfFileView) | function | ×3 | ×2 | A PDF at phone width with pinch and button zoom. | `src/frontend/features/mobile/files/PdfFileView.tsx:27-80` |

<a id="interface-PdfFileView"></a>

**`PdfFileView`** · `src/frontend/features/mobile/files/PdfFileView.tsx:27-80` · function · ×3 files · ×2 uses

```tsx
export function PdfFileView({ path }: { path: string })
```

A PDF at phone width with pinch and button zoom.
