# `src/frontend/features/latex/DownloadPdfButton.tsx`

Button in the LaTeX workbench that saves the built PDF under the document's own name.

Consumes:
- The URL of the latest built PDF, null while there is none

Provides:
- Saves the PDF's bytes as a browser download under the given file name

Facts:
- A failed download shows only as a red button until a later one succeeds; no message is reported

## Directory

- [`src/frontend/features/latex/`](../latex.md)

## Imports

- [`src/frontend/components/ui/IconButton.tsx`](../../components/ui/IconButton.tsx.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/download.ts`](../../lib/download.ts.md)

## Imported by

- [`src/frontend/features/latex/LatexWorkbench.tsx`](LatexWorkbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DownloadPdfButton`](#interface-DownloadPdfButton) | function | ×1 | ×1 | Saves the PDF at `pdfUrl` as `fileName`. Disabled without a PDF, red after a failed download until the next one works. | `src/frontend/features/latex/DownloadPdfButton.tsx:11-25` |

<a id="interface-DownloadPdfButton"></a>

**`DownloadPdfButton`** · `src/frontend/features/latex/DownloadPdfButton.tsx:11-25` · function · ×1 files · ×1 uses

```tsx
export function DownloadPdfButton({ pdfUrl, fileName }: { pdfUrl: string | null; fileName: string })
```

Saves the PDF at `pdfUrl` as `fileName`. Disabled without a PDF, red after a failed download until the next one works.
