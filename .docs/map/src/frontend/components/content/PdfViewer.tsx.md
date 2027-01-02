# `src/frontend/components/content/PdfViewer.tsx`

The scrolling PDF viewer: zoom, page tracking, jump to a spot, and flash-free replacement by a rebuilt PDF.

Shows long or heavy PDFs without downloading or drawing them whole: it requests only the byte ranges it needs and draws only pages near the visible area. When a document is rebuilt, the new version loads hidden behind the old one and takes over once its pages near the visible area have drawn or failed to, keeping zoom and scroll position. Double clicks and reveal requests translate between spots on a page and words.

Consumes:
- A PDF address that supports range requests and whose bytes never change; a rebuilt file needs a new address
- The helpers in `pdf/` for page layout, the window of drawn pages, zoom and text lookup

Provides:
- Page change, page aspect and page-render-settled (drawn or failed) callbacks, plus the scrolling element for pointer input over the pages
- A report of the address whose document did not load
- Double clicks reported as page, spot in PDF points and the word there
- Reveal requests that scroll a spot or a word's line to a third of the height and mark it briefly
- A slot for overlays drawn over each page

Invariants:
- It must be imported through `LazyPdfViewer` or by a module that is itself loaded on demand, as the annotated PDF viewer is, or the PDF libraries land in the server bundle
- The range-loading options object must keep one identity, since react-pdf reloads the document when it changes
- Each address gets its own document element: pages kept across an address change would render against a destroyed document
- The scroller needs `overflow-anchor: none`, otherwise native scroll anchoring adds a second correction after width changes
- Only the shown layer's pages box is handed to the zoom hook, never the hidden incoming one

State:
- The shown and the incoming document with their page ratios live in React state, side by side until the swap
- The last loaded document per layer is kept in a ref, so a superseded load never lays out

Facts:
- While the zoom changes, the pages are stretched by a CSS transform inside a box of the stretched size and laid out anew once it rests
- A change of the viewer's width lays the pages out at once but redraws them only after 150 ms at rest; until then their pictures scale
- Replacing a file under the same address mixes ranges of two builds into an invalid PDF
- The swap in place only happens under an unchanged `documentKey`; without one every new address starts over
- An incoming document that fails to load replaces the shown one at once with its error
- Pages are first laid out with page 1's ratio and corrected when all page sizes are read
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
- [`src/frontend/hooks/useDebouncedValue.ts`](../../hooks/useDebouncedValue.ts.md)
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
| [`PdfPageBox`](#interface-PdfPageBox) | type | ×2 | ×2 | Page `width`, and the space above the first page and below the last, in px. | `src/frontend/components/content/PdfViewer.tsx:24` |
| [`PdfReveal`](#interface-PdfReveal) | type | ×2 | ×2 | A spot to bring into view: the page's first text line that holds one of `words`, else `y` PDF points down from its top.… | `src/frontend/components/content/PdfViewer.tsx:27` |
| [`PdfViewer`](#interface-PdfViewer) | function | ×1 | ×2 | Shows a PDF's pages in a scroller with zoom controls. A new `url` starts over, unless `documentKey` stays the same. | `src/frontend/components/content/PdfViewer.tsx:47-421` |

<a id="interface-PdfPageBox"></a>

**`PdfPageBox`** · `src/frontend/components/content/PdfViewer.tsx:24` · type · ×2 files · ×2 uses

```tsx
export type PdfPageBox
```

Page `width`, and the space above the first page and below the last, in px.

<a id="interface-PdfReveal"></a>

**`PdfReveal`** · `src/frontend/components/content/PdfViewer.tsx:27` · type · ×2 files · ×2 uses

```tsx
export type PdfReveal
```

A spot to bring into view: the page's first text line that holds one of `words`, else `y` PDF points down from its top. A new `key` reveals it again.

<a id="interface-PdfViewer"></a>

**`PdfViewer`** · `src/frontend/components/content/PdfViewer.tsx:47-421` · function · ×1 files · ×2 uses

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
  onPageRenderSettled,
  onLoadFailed,
  pageBox,
  onPageDoubleClick,
  reveal,
}: {
  /** Must name bytes that never change: the file loads in ranges, and those of two builds mix into an invalid PDF. */
  url: string
  /** Gets the first page's height / width. */
  onPageAspect?: (ratio: number) => void
  initialPage?: number
  onPageChange?: (page: number) => void
  /** Px of the viewer under a floating bar: pages start below it and scroll on underneath. */
  topInset?: number
  /** Draws over each page, unclipped. `pageWidth` is the rendered width in px. */
  renderPageOverlay?: (page: number, pageWidth: number, pageCount: number) => ReactNode
  onScrollerChange?: (scroller: HTMLDivElement | null) => void
  /** A new `url` under the same key replaces the shown pages once its own have drawn, and keeps zoom and scroll position. */
  documentKey?: string
  /** Gets the shown url each time one of its pages finished drawing, or failed to, and when a new url swaps in. */
  onPageRenderSettled?: (url: string) => void
  /** Gets a url whose document did not load. */
  onLoadFailed?: (url: string) => void
  pageBox?: PdfPageBox
  /** Gets the spot in PDF points from the page's top-left corner, and the word selected there or else nearest to it. */
  onPageDoubleClick?: (page: number, x: number, y: number, word: PdfWord) => void
  /** Scrolls to its spot once the document has laid out, and marks it briefly. */
  reveal?: PdfReveal
})
```

Shows a PDF's pages in a scroller with zoom controls. A new `url` starts over, unless `documentKey` stays the same.
