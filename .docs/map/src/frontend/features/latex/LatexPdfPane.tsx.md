# `src/frontend/features/latex/LatexPdfPane.tsx`

PDF side of the LaTeX workbench: shows the built document and swaps in new builds without losing the reader's place.

Wraps the shared PDF viewer with what a live build needs: a progress bar while building, a message without a PDF, jumps to a spot found from the source, and clickable gaps between slides that choose where the next slide goes.

Consumes:
- The shared PDF viewer, which reloads in place while the document key stays the same and reports a URL whose page render settled or whose load failed
- Page layout box from the workbench, so pages line up with the editor

Provides:
- Zoom and scroll position survive a rebuild of the same document
- Double-clicks as page, PDF-point position and nearest word, for source lookup
- A marked gap between pages that Escape clears
- An optional `onPageRenderSettled` once a page has drawn or failed to draw

Invariants:
- The document key must stay stable across builds of one root, only the URL changes

State:
- The URL whose pages are on screen and the URL that failed to load, in component state; the progress bar runs while a new URL is neither

Facts:
- A new PDF that fails to load ends the progress bar through the viewer's load-failure report; there is no timeout
- The gap overlay callback is kept stable through a ref on purpose: otherwise every parent render redraws all page overlays
- No gap is clickable below the last page

## Directory

- [`src/frontend/features/latex/`](../latex.md)

## Imports

- [`src/frontend/components/content/LazyPdfViewer.tsx`](../../components/content/LazyPdfViewer.tsx.md)
- [`src/frontend/components/content/PdfViewer.tsx`](../../components/content/PdfViewer.tsx.md)
- [`src/frontend/components/content/pdf/pdfLayout.ts`](../../components/content/pdf/pdfLayout.ts.md)
- [`src/frontend/components/content/pdf/pdfText.ts`](../../components/content/pdf/pdfText.ts.md)

## Imported by

- [`src/frontend/features/latex/LatexWorkbench.tsx`](LatexWorkbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LatexPdfPane`](#interface-LatexPdfPane) | function | ×1 | ×1 | The built PDF. A new `url` for the same `documentKey` reloads in place, keeping zoom and scroll position. The old build… | `src/frontend/features/latex/LatexPdfPane.tsx:33-103` |

<a id="interface-LatexPdfPane"></a>

**`LatexPdfPane`** · `src/frontend/features/latex/LatexPdfPane.tsx:33-103` · function · ×1 files · ×1 uses

```tsx
export function LatexPdfPane({ url, documentKey, building, emptyMessage, pageBox, onPageDoubleClick, reveal, slideGap, onPageRenderSettled }: {
  url: string | null
  documentKey: string | null
  building: boolean
  /** Shown while there is no PDF and no build runs. */
  emptyMessage: string | null
  pageBox: PdfPageBox
  /** `x` and `y` are PDF points from the page's top-left corner, `word` is the clicked or nearest one. */
  onPageDoubleClick?: (page: number, x: number, y: number, word: PdfWord) => void
  /** A spot to scroll to and mark, a new `key` repeats it. */
  reveal?: PdfReveal
  /** Makes the gaps between pages clickable: `onChoose` gets the page above, Escape calls `onClear`. */
  slideGap?: { marked: number | null; onChoose: (page: number) => void; onClear: () => void }
  /** A page of the PDF has drawn, or failed to. */
  onPageRenderSettled?: () => void
})
```

The built PDF. A new `url` for the same `documentKey` reloads in place, keeping zoom and scroll position.
The old build stays on screen until the new one has drawn. A new one that cannot be loaded replaces it with the load error.
