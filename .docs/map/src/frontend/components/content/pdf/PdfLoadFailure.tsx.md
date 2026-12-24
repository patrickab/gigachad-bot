# `src/frontend/components/content/pdf/PdfLoadFailure.tsx`

What the PDF views show when a document does not load: a plain error, or "File missing" for one error name it knows.

Consumes:
- The load error react-pdf reports and the document's address

Provides:
- One failure display for the viewer and the page preview

Facts:
- A missing file is recognized only by the error name `MissingPDFException`; the locked pdf.js 6.5 reports a 404 as `ResponseException` with a `missing` flag instead, so a missing file shows the plain error
- The file name comes from the address's `path` parameter if present, else from its last segment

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
