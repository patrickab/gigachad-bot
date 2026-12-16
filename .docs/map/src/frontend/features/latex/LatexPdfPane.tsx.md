# `src/frontend/features/latex/LatexPdfPane.tsx`

?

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
| [`LatexPdfPane`](#interface-LatexPdfPane) | function | ×1 | ×1 | The built PDF. A new `url` for the same `documentKey` reloads in place and keeps zoom and scroll position. | `src/frontend/features/latex/LatexPdfPane.tsx:42-103` |

<a id="interface-LatexPdfPane"></a>

**`LatexPdfPane`** · `src/frontend/features/latex/LatexPdfPane.tsx:42-103` · function · ×1 files · ×1 uses

```tsx
export function LatexPdfPane({ url, documentKey, building, emptyMessage, pageBox, onPageDoubleClick, reveal, slideGap }: {
  url: string | null
  documentKey: string | null
  building: boolean
  emptyMessage: string | null
  pageBox: PdfPageBox
  onPageDoubleClick?: (page: number, x: number, y: number, word: PdfWord) => void
  reveal?: PdfReveal
  slideGap?: { marked: number | null; onChoose: (page: number) => void; onClear: () => void }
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
