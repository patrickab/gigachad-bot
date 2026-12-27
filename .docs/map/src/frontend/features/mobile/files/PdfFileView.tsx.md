# `src/frontend/features/mobile/files/PdfFileView.tsx`

Shows a PDF on the phone at screen width, zoomed by pinch or touch buttons.

The shared PDF viewer offers its zoom controls only on mouse hover, so the phone zooms by widening the frame the viewer lays out in, which redraws the pages sharply at the new width.

Consumes:
- The shared PDF viewer, which fits pages to its container's width and scrolls vertically itself

Provides:
- The spot between the fingers stays in place horizontally while zooming
- A new path under the same document key swaps in behind the shown pages and keeps zoom and scroll position; without a key the path identifies the document

Invariants:
- Zoom stops where pages reach the viewer's largest render width; a wider frame only adds margin

State:
- Zoom, its settled value and the zoom anchor, in component state

Facts:
- During a pinch the frame is only CSS-scaled; the real width follows 150 ms after the zoom rests, because each width change re-renders the pages
- Horizontal scrolling belongs to this file's frame, vertical scrolling to the viewer
- It ends `open_file` and `app_load` once a first page has drawn

## Directory

- [`src/frontend/features/mobile/files/`](../files.md)

## Imports

- [`src/frontend/components/content/LazyPdfViewer.tsx`](../../../components/content/LazyPdfViewer.tsx.md)
- [`src/frontend/components/content/pdf/pdfLayout.ts`](../../../components/content/pdf/pdfLayout.ts.md)
- [`src/frontend/features/mobile/files/ViewControls.tsx`](ViewControls.tsx.md)
- [`src/frontend/features/mobile/ui.tsx`](../ui.tsx.md)
- [`src/frontend/hooks/useDebouncedValue.ts`](../../../hooks/useDebouncedValue.ts.md)
- [`src/frontend/hooks/useElementSize.ts`](../../../hooks/useElementSize.ts.md)
- [`src/frontend/hooks/useTwoFingerGesture.ts`](../../../hooks/useTwoFingerGesture.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/mobile/files/FileReader.tsx`](FileReader.tsx.md)
- [`src/frontend/features/mobile/files/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PdfFileView`](#interface-PdfFileView) | function | ×4 | ×3 | A PDF at phone width with pinch and button zoom. `documentKey` names the document when its `path` changes with its… | `src/frontend/features/mobile/files/PdfFileView.tsx:29-84` |

<a id="interface-PdfFileView"></a>

**`PdfFileView`** · `src/frontend/features/mobile/files/PdfFileView.tsx:29-84` · function · ×4 files · ×3 uses

```tsx
export function PdfFileView({ path, documentKey = path }: { path: string; documentKey?: string })
```

A PDF at phone width with pinch and button zoom. `documentKey` names the document when its `path` changes with its content.
