# `src/frontend/components/content/PdfViewer.tsx`

The scrolling PDF viewer: zoom, page tracking, jump to a spot, and flash-free replacement by a rebuilt PDF.

Shows long or heavy PDFs without downloading or drawing them whole: it requests only the byte ranges it needs and draws only pages near the visible area. When a document is rebuilt, the new version loads hidden behind the old one and takes over once its pages near the visible area have drawn or failed to, keeping zoom and scroll position. Double clicks and reveal requests translate between spots on a page and words.

Consumes:
- A PDF address that supports range requests and whose bytes never change; a rebuilt file needs a new address
- The helpers in `pdf/` for page layout, the window of drawn pages, zoom and text lookup

Provides:
- Page change, page drawn and page aspect callbacks, plus the scrolling element for pointer input over the pages
- Double clicks reported as page, spot in PDF points and the word there
- Reveal requests that scroll a spot or a word's line to a third of the height and mark it briefly
- A slot for overlays drawn over each page

Invariants:
- It must be imported through `LazyPdfViewer` or by a module that is itself loaded on demand, as the annotated PDF viewer is, or the PDF libraries land in the server bundle
- The range-loading options object must keep one identity, since react-pdf reloads the document when it changes
- Each address gets its own document element: pages kept across an address change would render against a destroyed document
- The scroller needs `overflow-anchor: none`, otherwise native scroll anchoring adds a second correction after width changes

State:
- The shown and the incoming document with their page ratios live in React state, side by side until the swap
- The last loaded document per layer is kept in a ref, so a superseded load never lays out

Facts:
- Replacing a file under the same address mixes ranges of two builds into an invalid PDF
- The swap in place only happens under an unchanged `documentKey`; without one every new address starts over
- An incoming document that fails to load replaces the shown one at once with its error
- Pages are first laid out with page 1's ratio and corrected when all page sizes are read
- Loading the module patches `console.error` globally to drop react-pdf's text-layer cancellation message
- A reveal is repeated only when its `key` changes

## Directory

- [`src/frontend/components/content/`](../content.md)

## Imports

- [`src/frontend/components/content/pdf/PdfLoadFailure.tsx`](pdf/PdfLoadFailure.tsx.md)
- [`src/frontend/components/content/pdf/PdfPageSlot.tsx`](pdf/PdfPageSlot.tsx.md)
- [`src/frontend/components/content/pdf/PdfZoomControls.tsx`](pdf/PdfZoomControls.tsx.md)
- [`src/frontend/components/content/pdf/pdf.css`](pdf/pdf.css.md)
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
| [`PdfPageBox`](#interface-PdfPageBox) | type | ×2 | ×2 | Page layout set by the parent: page `width`, and the scroller's px above the first page and below the last. | `src/frontend/components/content/PdfViewer.tsx:37` |
| [`PdfReveal`](#interface-PdfReveal) | type | ×2 | ×2 | A spot to bring into view: `y` PDF points down from the top of 1-based `page`, or the middle of the first text line of… | `src/frontend/components/content/PdfViewer.tsx:40` |
| [`PdfViewer`](#interface-PdfViewer) | function | ×1 | ×2 | PDF viewer with zoom and page tracking. | `src/frontend/components/content/PdfViewer.tsx:76-464` |

<a id="interface-PdfPageBox"></a>

**`PdfPageBox`** · `src/frontend/components/content/PdfViewer.tsx:37` · type · ×2 files · ×2 uses

```tsx
export type PdfPageBox
```

Page layout set by the parent: page `width`, and the scroller's px above the first page and below the last.

<a id="interface-PdfReveal"></a>

**`PdfReveal`** · `src/frontend/components/content/PdfViewer.tsx:40` · type · ×2 files · ×2 uses

```tsx
export type PdfReveal
```

A spot to bring into view: `y` PDF points down from the top of 1-based `page`, or the middle of the first text line of the page holding one of `words`. A new `key` reveals it again.

<a id="interface-PdfViewer"></a>

**`PdfViewer`** · `src/frontend/components/content/PdfViewer.tsx:76-464` · function · ×1 files · ×2 uses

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
