# `src/frontend/components/content/PdfViewer.tsx`

The scrolling PDF viewer: loads byte ranges, draws only pages near the viewport, swaps in a rebuilt document without a…

## Directory

- [`src/frontend/components/content/`](../content.md)

## Imports

- [`src/frontend/components/content/pdf/PdfLoadFailure.tsx`](pdf/PdfLoadFailure.tsx.md)
- [`src/frontend/components/content/pdf/PdfPageSlot.tsx`](pdf/PdfPageSlot.tsx.md)
- [`src/frontend/components/content/pdf/PdfZoomControls.tsx`](pdf/PdfZoomControls.tsx.md)
- [`src/frontend/components/content/pdf/pdfCanvas.ts`](pdf/pdfCanvas.ts.md)
- [`src/frontend/components/content/pdf/pdfLayout.ts`](pdf/pdfLayout.ts.md)
- [`src/frontend/components/content/pdf/pdfText.ts`](pdf/pdfText.ts.md)
- [`src/frontend/components/content/pdf/pdfjsWorker.ts`](pdf/pdfjsWorker.ts.md)
- [`src/frontend/components/content/pdf/usePdfPageWindow.ts`](pdf/usePdfPageWindow.ts.md)
- [`src/frontend/components/content/pdf/usePdfZoom.ts`](pdf/usePdfZoom.ts.md)
- [`src/frontend/hooks/useEventListener.ts`](../../hooks/useEventListener.ts.md)

## Imported by

- [`src/frontend/components/content/LazyPdfViewer.tsx`](LazyPdfViewer.tsx.md)
- [`src/frontend/features/editor/pdf/AnnotatedPdfViewer.tsx`](../../features/editor/pdf/AnnotatedPdfViewer.tsx.md)
- [`src/frontend/features/latex/LatexPdfPane.tsx`](../../features/latex/LatexPdfPane.tsx.md)
- [`src/frontend/features/latex/useSynctex.ts`](../../features/latex/useSynctex.ts.md)
- [`src/frontend/features/workbench/WorkbenchSplit.tsx`](../../features/workbench/WorkbenchSplit.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PdfPageBox`](#interface-PdfPageBox) | type | ×2 | ×2 | Page layout set by the parent: page `width`, and the scroller's px above the first page and below the last. | `src/frontend/components/content/PdfViewer.tsx:36` |
| [`PdfReveal`](#interface-PdfReveal) | type | ×2 | ×2 | A spot to bring into view: `y` PDF points down from the top of 1-based `page`, or the middle of the first text line of… | `src/frontend/components/content/PdfViewer.tsx:39` |
| [`PdfViewer`](#interface-PdfViewer) | function | ×1 | ×2 | PDF viewer with zoom and page tracking. | `src/frontend/components/content/PdfViewer.tsx:75-462` |

<a id="interface-PdfPageBox"></a>

**`PdfPageBox`** · `src/frontend/components/content/PdfViewer.tsx:36` · type · ×2 files · ×2 uses

```tsx
export type PdfPageBox
```

Page layout set by the parent: page `width`, and the scroller's px above the first page and below the last.

<a id="interface-PdfReveal"></a>

**`PdfReveal`** · `src/frontend/components/content/PdfViewer.tsx:39` · type · ×2 files · ×2 uses

```tsx
export type PdfReveal
```

A spot to bring into view: `y` PDF points down from the top of 1-based `page`, or the middle of the first text line of the page holding one of `words`. A new `key` reveals it again.

<a id="interface-PdfViewer"></a>

**`PdfViewer`** · `src/frontend/components/content/PdfViewer.tsx:75-462` · function · ×1 files · ×2 uses

```tsx
export function PdfViewer({
  url,
  onPageAspect,
  initialPage = 1,
  onPageChange,
  topInset = 0,
  renderPageOverlay,
  onScrollerChange,
  documentKey,
  onPageRendered,
  pageBox,
  onPageDoubleClick,
  reveal,
}: {
  url: string
  onPageAspect?: (ratio: number) => void
  initialPage?: number
  onPageChange?: (page: number) => void
  topInset?: number
  renderPageOverlay?: (page: number, pageWidth: number, pageCount: number) => ReactNode
  onScrollerChange?: (scroller: HTMLDivElement | null) => void
  documentKey?: string
  onPageRendered?: (url: string) => void
  pageBox?: PdfPageBox
  onPageDoubleClick?: (page: number, x: number, y: number, word: PdfWord) => void
  reveal?: PdfReveal
})
```

PDF viewer with zoom and page tracking.

- `topInset` px of the viewer sit under a floating bar: pages start below it and scroll on underneath
- `renderPageOverlay` draws over each page, unclipped, given the page's rendered width in px and the document's page count
- `onScrollerChange` hands out the scrolling element, e.g. for pointer input over the pages
- Controls show only while the pointer is near them
- `documentKey` names the document apart from its `url`: a new `url` under the same key loads behind the shown pages and swaps in once its pages near the viewport have drawn, keeping zoom and scroll position, while a new key starts over
- `onPageRendered` gets the shown url each time one of its pages finished drawing, or failed to, and when a new url swaps in
- `pageBox` sets the page width and the space around the pages, e.g. to line them up with a neighboring pane
- `onPageDoubleClick` gets the double-clicked page, the spot on it in PDF points from its top-left corner at any zoom, and the word the double-click selected there, else the page's word nearest the spot (empty when none is near), with the clicked character's offset in it and its occurrence on its rendered line
- `reveal` scrolls its spot to a third of the scroller's height once the document has laid out and marks it briefly, a new `key` repeats it
- Only pages near the viewport hold a canvas, the rest are sized placeholders
