# `src/frontend/lib/download.ts`

Save `blob` as `fileName` through an object URL: the `download` attribute of a cross-origin link is ignored.

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imported by

- [`src/frontend/features/editor/pdf/AnnotatedPdfViewer.tsx`](../features/editor/pdf/AnnotatedPdfViewer.tsx.md)
- [`src/frontend/features/latex/DownloadPdfButton.tsx`](../features/latex/DownloadPdfButton.tsx.md)
- [`src/frontend/features/learn/LearnSidebar.tsx`](../features/learn/LearnSidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`saveBlob`](#interface-saveBlob) | function | ×3 | ×3 | Save `blob` as `fileName` through an object URL: the `download` attribute of a cross-origin link is ignored. | `src/frontend/lib/download.ts:2-9` |

<a id="interface-saveBlob"></a>

**`saveBlob`** · `src/frontend/lib/download.ts:2-9` · function · ×3 files · ×3 uses

```ts
export function saveBlob(blob: Blob, fileName: string)
```

Save `blob` as `fileName` through an object URL: the `download` attribute of a cross-origin link is ignored.
