# `src/frontend/features/editor/RawFileView.tsx`

Shows an image or PDF from its raw file URL, the way the file finder previews them.

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imports

- [`src/frontend/components/content/LazyPdfViewer.tsx`](../../components/content/LazyPdfViewer.tsx.md)
- [`src/frontend/components/content/MissingFile.tsx`](../../components/content/MissingFile.tsx.md)
- [`src/frontend/hooks/useFollowFiles.ts`](../../hooks/useFollowFiles.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)

## Imported by

- [`src/frontend/app/_components/TabContent.tsx`](../../app/_components/TabContent.tsx.md)
- [`src/frontend/features/editor/DocumentEditor.tsx`](DocumentEditor.tsx.md)
- [`src/frontend/features/editor/FileViewer.tsx`](FileViewer.tsx.md)
- [`src/frontend/features/editor/RootFileView.tsx`](RootFileView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`RawFileView`](#interface-RawFileView) | function | ×4 | ×5 | Image and PDF render from the raw file URL, the way the file finder previews them. | `src/frontend/features/editor/RawFileView.tsx:12-22` |

<a id="interface-RawFileView"></a>

**`RawFileView`** · `src/frontend/features/editor/RawFileView.tsx:12-22` · function · ×4 files · ×5 uses

```tsx
export function RawFileView({ path, kind }: { path: string; kind: "image" | "pdf" })
```

Image and PDF render from the raw file URL, the way the file finder previews them.
