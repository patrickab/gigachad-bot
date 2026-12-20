# `src/frontend/features/latex/DownloadPdfButton.tsx`

The LaTeX workbench's download button: saves the built PDF under the document's name.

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
