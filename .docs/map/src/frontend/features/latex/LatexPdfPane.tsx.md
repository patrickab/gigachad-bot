# `src/frontend/features/latex/LatexPdfPane.tsx`

PDF side of the LaTeX workbench: shows the built document and swaps in new builds without losing the reader's place.

Wraps the shared PDF viewer with what a live build needs: a progress bar while building, a message without a PDF, jumps to a spot found from the source, and clickable gaps between slides that choose where the next slide goes.

Consumes:
- The shared PDF viewer, which reloads in place while the document key stays the same
- Page layout box from the workbench, so pages line up with the editor

Provides:
- Zoom and scroll position survive a rebuild of the same document
- Double-clicks as page, PDF-point position and nearest word, for source lookup
- A marked gap between pages that Escape clears

Invariants:
- The document key must stay stable across builds of one root, only the URL changes

State:
- The URL whose pages are on screen, in component state; the progress bar runs until it matches the wanted one

Facts:
- A new PDF that never draws, e.g. one that failed to load, ends the progress bar after a 2 s timeout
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
| [`LatexPdfPane`](#interface-LatexPdfPane) | function | ×1 | ×1 | The built PDF. A new `url` for the same `documentKey` reloads in place and keeps zoom and scroll position. | `src/frontend/features/latex/LatexPdfPane.tsx:46-112` |

<a id="interface-LatexPdfPane"></a>

**`LatexPdfPane`** · `src/frontend/features/latex/LatexPdfPane.tsx:46-112` · function · ×1 files · ×1 uses

```tsx
export function LatexPdfPane({ url, documentKey, building, emptyMessage, pageBox, onPageDoubleClick, reveal, slideGap, onDrawn }: {
  url: string | null
  documentKey: string | null
  building: boolean
  emptyMessage: string | null
  pageBox: PdfPageBox
  onPageDoubleClick?: (page: number, x: number, y: number, word: PdfWord) => void
  reveal?: PdfReveal
  slideGap?: { marked: number | null; onChoose: (page: number) => void; onClear: () => void }
  /** A page of the PDF has drawn. */
  onDrawn?: () => void
})
```

The built PDF. A new `url` for the same `documentKey` reloads in place and keeps zoom and scroll position.

- The pages stay sharp and the old build stays on screen until the new one's pages have drawn
- A thin progress bar shows while a build runs and until the new PDF has swapped in
- Without a PDF it shows the build progress or `emptyMessage`
- Pages lay out in `pageBox`, lined up with the editor
- `onPageDoubleClick` gets the double-clicked page, the spot on it in PDF points from its top-left corner, and the word selected there or the page's word nearest it (empty when none) with the clicked character's offset in it and its occurrence on its rendered line
- `reveal` scrolls to a spot and marks it, a new `key` repeats it
- `slideGap` makes the gaps between pages clickable (`onChoose` gets the page above), keeps a line in the gap below its `marked` page, Escape in the pane clears it (`onClear`)
