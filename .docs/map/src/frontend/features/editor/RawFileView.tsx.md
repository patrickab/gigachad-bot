# `src/frontend/features/editor/RawFileView.tsx`

Read-only view of an image or PDF file on disk that refreshes when the file changes.

The shared viewer for files shown as themselves, used by the file finder's preview, the file panel and the document editor.

Consumes:
- The backend's raw file URL, with a version that forces a new read, and the ETag of the file's bytes
- The change feed for followed files
- The page's performance records, for the running `open_file` interaction

Provides:
- A reported change reloads the file only when its ETag differs or cannot be told
- A PDF keeps its scroll position across a refresh
- An image that does not load shows the shared missing-file state
- An optional `onShown` once the image is loaded or a PDF page is drawn or failed to draw, and `onLoadFailed` once an image does not load
- Ends `open_file.shown` for its path when drawn and cancels `open_file` when an image fails

Invariants:
- The PDF viewer is keyed by path, not by URL: keying by URL would remount it on every change

Facts:
- Change reports also come for unchanged files, when a watch starts and after a reconnect, which is why the ETag is compared
- A PDF whose document fails to load reports neither callback

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imports

- [`src/frontend/components/content/LazyPdfViewer.tsx`](../../components/content/LazyPdfViewer.tsx.md)
- [`src/frontend/components/content/MissingFile.tsx`](../../components/content/MissingFile.tsx.md)
- [`src/frontend/hooks/useFollowFiles.ts`](../../hooks/useFollowFiles.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/perf/index.ts`](../../lib/perf/index.ts.md)

## Imported by

- [`src/frontend/features/editor/DocumentEditor.tsx`](DocumentEditor.tsx.md)
- [`src/frontend/features/editor/FileViewer.tsx`](FileViewer.tsx.md)
- [`src/frontend/features/editor/RootFileView.tsx`](RootFileView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`RawFileView`](#interface-RawFileView) | function | ×3 | ×4 | `onShown` is called once the image or a page is drawn, `onLoadFailed` only for an image that could not be read. | `src/frontend/features/editor/RawFileView.tsx:14-43` |

<a id="interface-RawFileView"></a>

**`RawFileView`** · `src/frontend/features/editor/RawFileView.tsx:14-43` · function · ×3 files · ×4 uses

```tsx
export function RawFileView({ path, kind, onShown, onLoadFailed }: { path: string; kind: "image" | "pdf"; onShown?: () => void; onLoadFailed?: () => void })
```

`onShown` is called once the image or a page is drawn, `onLoadFailed` only for an image that could not be read.
