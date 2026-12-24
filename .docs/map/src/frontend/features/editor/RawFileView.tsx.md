# `src/frontend/features/editor/RawFileView.tsx`

Read-only view of an image or PDF file on disk that refreshes when the file changes.

The shared viewer for files shown as themselves, used by the file finder's preview, the file panel and the document editor.

Consumes:
- The backend's raw file URL, with a version that forces a new read
- The change feed for followed files

Provides:
- A PDF keeps its scroll position across a refresh
- An image that does not load shows the shared missing-file state

Invariants:
- The PDF viewer is keyed by path, not by URL: keying by URL would remount it on every change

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
