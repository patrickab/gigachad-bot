# `src/frontend/components/content/pdf/PdfLoadFailure.tsx`

What the PDF views show for a document that did not load: the missing state for a 404, else a plain error.

## Directory

- [`src/frontend/components/content/pdf/`](../pdf.md)

## Imports

- [`src/frontend/components/content/MissingFile.tsx`](../MissingFile.tsx.md)
- [`src/frontend/lib/paths.ts`](../../../lib/paths.ts.md)

## Imported by

- [`src/frontend/components/content/PdfViewer.tsx`](../PdfViewer.tsx.md)
- [`src/frontend/components/content/pdf/PdfPages.tsx`](PdfPages.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PdfLoadFailure`](#interface-PdfLoadFailure) | function | ×2 | ×2 | `error` is what react-pdf's `onLoadError` got for `url`. | `src/frontend/components/content/pdf/PdfLoadFailure.tsx:12-17` |

<a id="interface-PdfLoadFailure"></a>

**`PdfLoadFailure`** · `src/frontend/components/content/pdf/PdfLoadFailure.tsx:12-17` · function · ×2 files · ×2 uses

```tsx
export function PdfLoadFailure({ url, error }: { url: string; error: Error | null })
```

`error` is what react-pdf's `onLoadError` got for `url`.
