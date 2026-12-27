# `src/frontend/lib/download.ts`

Saves a generated file such as a PDF or Markdown to the user's device, in browser and desktop app

Provides:
- A blob saved under the given file name

Facts:
- The object URL is released a second later, not at once: the desktop app's WebKit view reads it asynchronously and would have nothing to save
- It goes through an object URL because browsers ignore the download name on a cross-origin link

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imported by

- [`src/frontend/components/content/PlotElement.tsx`](../components/content/PlotElement.tsx.md)
- [`src/frontend/features/editor/pdf/AnnotatedPdfViewer.tsx`](../features/editor/pdf/AnnotatedPdfViewer.tsx.md)
- [`src/frontend/features/latex/DownloadPdfButton.tsx`](../features/latex/DownloadPdfButton.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`saveBlob`](#interface-saveBlob) | function | ×3 | ×3 | Save `blob` as `fileName` through an object URL: the `download` attribute of a cross-origin link is ignored. | `src/frontend/lib/download.ts:8-15` |

<a id="interface-saveBlob"></a>

**`saveBlob`** · `src/frontend/lib/download.ts:8-15` · function · ×3 files · ×3 uses

```ts
export function saveBlob(blob: Blob, fileName: string)
```

Save `blob` as `fileName` through an object URL: the `download` attribute of a cross-origin link is ignored.
