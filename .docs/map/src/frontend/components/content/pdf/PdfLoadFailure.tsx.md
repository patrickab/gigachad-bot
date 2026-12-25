# `src/frontend/components/content/pdf/PdfLoadFailure.tsx`

What the PDF views show when a document does not load: "File missing" with its name, or a plain error.

Consumes:
- The load error react-pdf reports and the document's address

Provides:
- One failure display for the viewer and the page preview

Facts:
- A missing file is recognized by pdf.js's error name `ResponseException` with `missing` set (a 404); a pdf.js upgrade that renames either silently brings back the plain error, which the test with the installed pdf.js catches
- The error is matched by name because pdf.js is only loaded with the viewers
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
