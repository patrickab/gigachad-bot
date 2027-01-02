# `src/frontend/components/content/pdf`

Building blocks of the app's PDF viewer: drawing pages, zooming, theme tinting, finding words, and a small preview.

The scrolling PDF viewer one level up is assembled from these parts, and the LaTeX views, the presentation window, the workbench, canvas attachments and the PDF assistant use some of them directly. They exist so that long documents scroll and zoom without blank pages while only a few pages are drawn at full quality.

Every page has a box and a known offset before it is drawn (`pdfLayout.ts`): the first page's size stands in for all of them until every page's size is read. While the user scrolls, `usePdfPageWindow.ts` decides which pages are drawn in full and which keep only a small picture, and `PdfPageSlot.tsx` carries that out for one page, showing an older picture until the new drawing is ready. Zooming by buttons, Ctrl/Cmd + wheel, a trackpad pinch or two fingers goes through `usePdfZoom.ts`: the pages already laid out are only stretched, and are laid out and redrawn once the zoom rests; a narrow screen zooms further, up to the full page width. A page reports both a finished and a failed drawing, because the viewer waits for that report before it swaps in a rebuilt document. `pdfPassages.ts` reads the passages a user selects for comments, kept per page because only nearby pages have their text on screen, and `pdf.css` gives the drawn pages their look in each theme.

## Boundaries

- The page preview must be imported only through the lazy PDF entry point, or the PDF libraries land in the server bundle
- The worker setup must be imported before any PDF document renders

## Where to change

- Change how many pages around the visible area are drawn or kept as pictures: `src/frontend/components/content/pdf/usePdfPageWindow.ts`
- Change how pages, links or light paper look in a theme: `src/frontend/components/content/pdf/pdf.css`
- Fix figures or links that get the wrong color when a page is tinted to the theme: `src/frontend/components/content/pdf/PdfPageSlot.tsx`, `src/frontend/components/content/pdf/pdfPageRegions.ts`
- Fix blurry pages: `src/frontend/components/content/pdf/pdfCanvas.ts`
- Fix a double-click that picks the wrong word, or a revealed word that scrolls to the wrong line: `src/frontend/components/content/pdf/pdfText.ts`

## Parent

- [`src/frontend/components/content/`](../content.md)

## Contents

| Name                                                | Description |
| --------------------------------------------------- | --- |
| [`PdfLoadFailure.tsx`](pdf/PdfLoadFailure.tsx.md)   | What the PDF views show when a document does not load: "File missing" with its name, or a plain error. |
| [`PdfPageSlot.tsx`](pdf/PdfPageSlot.tsx.md)         | One page of the PDF viewer: draws it, bridges redraws with an older picture, and tints it to the app's theme. |
| [`PdfPages.tsx`](pdf/PdfPages.tsx.md)               | Shows all pages of a PDF stacked at a fixed width, for small read-only previews. |
| [`PdfZoomControls.tsx`](pdf/PdfZoomControls.tsx.md) | The PDF viewer's floating buttons: zoom out, zoom presets, zoom in, and light or dark paper. |
| [`pdf.css`](pdf/pdf.css.md)                         | Gives PDF pages the theme's paper and text colours while images and slides keep their own. |
| [`pdfCanvas.ts`](pdf/pdfCanvas.ts.md)               | Canvas helpers of the PDF viewer: sharp pages at any screen scaling, and small stand-in pictures of pages. |
| [`pdfLayout.ts`](pdf/pdfLayout.ts.md)               | Page geometry of the PDF viewer: page sizes, gaps, and where each page starts in the scroll area. |
| [`pdfPageRegions.ts`](pdf/pdfPageRegions.ts.md)     | Finds the images and links on a PDF page so theme coloring can spare them. |
| [`pdfPassages.ts`](pdf/pdfPassages.ts.md)           | Reads selected passages of a PDF and finds commented ones again on its pages. |
| [`pdfText.ts`](pdf/pdfText.ts.md)                   | Translates between spots on a PDF page and its words: which word was double-clicked, and where a word stands. |
| [`pdfjsWorker.ts`](pdf/pdfjsWorker.ts.md)           | Tells the PDF library where to load its background worker and image decoders from. |
| [`usePdfPageWindow.ts`](pdf/usePdfPageWindow.ts.md) | Decides which pages of the PDF viewer are drawn in full, which keep a small picture, and which hold nothing. |
| [`usePdfZoom.ts`](pdf/usePdfZoom.ts.md)             | The PDF viewer's zoom by buttons, Ctrl/Cmd + wheel, pinch and two fingers, keeping the zoomed spot in place. |

## Imports from

- [`src/frontend/components/content/`](../content.md)
- [`src/frontend/components/content/passages/`](passages.md)
- [`src/frontend/components/ui/`](../ui.md)
- [`src/frontend/hooks/`](../../hooks.md)
- [`src/frontend/lib/`](../../lib.md)

## Imported by

- [`src/frontend/components/content/`](../content.md)
- [`src/frontend/features/editor/canvas/attachments/`](../../features/editor/canvas/attachments.md)
- [`src/frontend/features/editor/pdf/`](../../features/editor/pdf.md)
- [`src/frontend/features/latex/`](../../features/latex.md)
- [`src/frontend/features/latex/present/`](../../features/latex/present.md)
- [`src/frontend/features/workbench/`](../../features/workbench.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PdfDocument`](pdf/pdfLayout.ts.md#interface-PdfDocument) | type | ×5 | ×11 |  | `src/frontend/components/content/pdf/pdfLayout.ts:4` |
| [`PdfWord`](pdf/pdfText.ts.md#interface-PdfWord) | type | ×3 | ×3 | The word at a double-clicked spot: `text` (empty when none), the clicked character's `offset` in it in code points, and… | `src/frontend/components/content/pdf/pdfText.ts:12` |
| [`RENDER_WIDTH`](pdf/pdfLayout.ts.md#interface-RENDER_WIDTH) | constant | ×3 | ×4 | Widest a page draws at zoom 1, in px. | `src/frontend/components/content/pdf/pdfLayout.ts:8` |
| [`PAGE_GAP`](pdf/pdfLayout.ts.md#interface-PAGE_GAP) | constant | ×2 | ×2 | Px between two pages. | `src/frontend/components/content/pdf/pdfLayout.ts:10` |
| [`PAGE_SIDE_GAP`](pdf/pdfLayout.ts.md#interface-PAGE_SIDE_GAP) | constant | ×2 | ×2 | Px left and right of a fitted page. | `src/frontend/components/content/pdf/pdfLayout.ts:12` |
| [`PDF_OPTIONS`](pdf/pdfjsWorker.ts.md#interface-PDF_OPTIONS) | constant | ×2 | ×2 | `options` of every react-pdf `Document`: one object, since a changed identity reloads the document. | `src/frontend/components/content/pdf/pdfjsWorker.ts:9` |
| [`PDF_SCOPES`](pdf/pdfPassages.ts.md#interface-PDF_SCOPES) | constant | ×2 | ×2 |  | `src/frontend/components/content/pdf/pdfPassages.ts:21-30` |
| [`readPageAspects`](pdf/pdfLayout.ts.md#interface-readPageAspects) | function | ×2 | ×2 | Every page's height / width, `fallback` for pages that fail to load. | `src/frontend/components/content/pdf/pdfLayout.ts:35-37` |
| [`readPdfPassage`](pdf/pdfPassages.ts.md#interface-readPdfPassage) | function | ×2 | ×2 | The selected text when it lies on one page. | `src/frontend/components/content/pdf/pdfPassages.ts:33-38` |
| [`PdfLoadFailure`](pdf/PdfLoadFailure.tsx.md#interface-PdfLoadFailure) | function | ×1 | ×1 | `error` is what react-pdf's `onLoadError` got for `url`. | `src/frontend/components/content/pdf/PdfLoadFailure.tsx:17-20` |
| [`PdfPageSlot`](pdf/PdfPageSlot.tsx.md#interface-PdfPageSlot) | constant | ×1 | ×1 | One page's box at its final size. An earlier or low-res picture covers it while it has no sharp drawing. | `src/frontend/components/content/pdf/PdfPageSlot.tsx:23-200` |
| [`PdfZoomControls`](pdf/PdfZoomControls.tsx.md#interface-PdfZoomControls) | function | ×1 | ×1 | Controls in the page's top-right corner. With a mouse they show while it is near them over `hostRef`, or while the zoom… | `src/frontend/components/content/pdf/PdfZoomControls.tsx:19-93` |
| [`clickedWord`](pdf/pdfText.ts.md#interface-clickedWord) | function | ×1 | ×1 | The `selected` word, or else the word of `pdfPage` nearest the spot `x`, `y` (PDF points from its top-left corner).… | `src/frontend/components/content/pdf/pdfText.ts:111-140` |
| [`doubleClickedWord`](pdf/pdfText.ts.md#interface-doubleClickedWord) | function | ×1 | ×1 | The word a double-click at `clientX` selected in `slot`, empty when the selection is no word or lies elsewhere. | `src/frontend/components/content/pdf/pdfText.ts:48-56` |
| [`openPage`](pdf/pdfLayout.ts.md#interface-openPage) | function | ×1 | ×2 | The 1-based `page` of `pdf`, null when the document was closed meanwhile. | `src/frontend/components/content/pdf/pdfLayout.ts:15-22` |
| [`pageTop`](pdf/pdfLayout.ts.md#interface-pageTop) | function | ×1 | ×1 | Top offset of 1-based `page` at `pageWidth`, relative to the first page. | `src/frontend/components/content/pdf/pdfLayout.ts:51-53` |
| [`pagesHeight`](pdf/pdfLayout.ts.md#interface-pagesHeight) | function | ×1 | ×1 | Height of all pages at `pageWidth`, each with the gap below it. | `src/frontend/components/content/pdf/pdfLayout.ts:56-58` |
| [`pdfSpotsOf`](pdf/pdfPassages.ts.md#interface-pdfSpotsOf) | function | ×1 | ×1 | The first and the last word of `range`, none when it lies outside the pages. | `src/frontend/components/content/pdf/pdfPassages.ts:52-60` |
| [`readPageAspect`](pdf/pdfLayout.ts.md#interface-readPageAspect) | function | ×1 | ×1 | Height / width of the 1-based `page`, null when it fails to load. | `src/frontend/components/content/pdf/pdfLayout.ts:25-32` |
| [`revealedY`](pdf/pdfText.ts.md#interface-revealedY) | function | ×1 | ×1 | PDF points from the top of `pdfPage` to the middle of its first text item that holds one of `words`, tried in order.… | `src/frontend/components/content/pdf/pdfText.ts:36-45` |
| [`scrollTopAfterWidthChange`](pdf/pdfLayout.ts.md#interface-scrollTopAfterWidthChange) | function | ×1 | ×1 | The `scrollTop` that shows the same spot of the same page once pages are `nextWidth` instead of `previousWidth` px wide. | `src/frontend/components/content/pdf/pdfLayout.ts:61-68` |
| [`useDevicePixelRatio`](pdf/pdfCanvas.ts.md#interface-useDevicePixelRatio) | function | ×1 | ×1 | Live `window.devicePixelRatio`, it changes with browser zoom and when moving between monitors. | `src/frontend/components/content/pdf/pdfCanvas.ts:27-29` |
| [`usePdfPageWindow`](pdf/usePdfPageWindow.ts.md#interface-usePdfPageWindow) | function | ×1 | ×1 | The page window of `scrollRef`. Placeholders render one at a time once `ready`, outward from the page of… | `src/frontend/components/content/pdf/usePdfPageWindow.ts:31-109` |
| [`usePdfZoom`](pdf/usePdfZoom.ts.md#interface-usePdfZoom) | function | ×1 | ×1 | Zoom of the pages in `pagesRef`, which scroll in `scrollRef` and are `renderWidth` px wide at zoom 1. | `src/frontend/components/content/pdf/usePdfZoom.ts:34-109` |

**`PdfDocument`** · `src/frontend/components/content/pdf/pdfLayout.ts:4` · type · ×5 files · ×11 uses

```ts
export type PdfDocument
```

**`PdfWord`** · `src/frontend/components/content/pdf/pdfText.ts:12` · type · ×3 files · ×3 uses

```ts
export type PdfWord
```

The word at a double-clicked spot: `text` (empty when none), the clicked character's `offset` in it in code points, and its `occurrence` among the equal words of its rendered line, both 0-based.

**`RENDER_WIDTH`** · `src/frontend/components/content/pdf/pdfLayout.ts:8` · constant · ×3 files · ×4 uses

```ts
export const RENDER_WIDTH
```

Widest a page draws at zoom 1, in px.

**`PAGE_GAP`** · `src/frontend/components/content/pdf/pdfLayout.ts:10` · constant · ×2 files · ×2 uses

```ts
export const PAGE_GAP
```

Px between two pages.

**`PAGE_SIDE_GAP`** · `src/frontend/components/content/pdf/pdfLayout.ts:12` · constant · ×2 files · ×2 uses

```ts
export const PAGE_SIDE_GAP
```

Px left and right of a fitted page.

**`PDF_OPTIONS`** · `src/frontend/components/content/pdf/pdfjsWorker.ts:9` · constant · ×2 files · ×2 uses

```ts
export const PDF_OPTIONS
```

`options` of every react-pdf `Document`: one object, since a changed identity reloads the document.

**`PDF_SCOPES`** · `src/frontend/components/content/pdf/pdfPassages.ts:21-30` · constant · ×2 files · ×2 uses

```ts
export const PDF_SCOPES: PassageScopes
```

**`readPageAspects`** · `src/frontend/components/content/pdf/pdfLayout.ts:35-37` · function · ×2 files · ×2 uses

```ts
export async function readPageAspects(pdf: PdfDocument, fallback: number): Promise<number[]>
```

Every page's height / width, `fallback` for pages that fail to load.

**`readPdfPassage`** · `src/frontend/components/content/pdf/pdfPassages.ts:33-38` · function · ×2 files · ×2 uses

```ts
export function readPdfPassage(range: Range, document: PassageDocument): ReadPassage | null
```

The selected text when it lies on one page.

**`PdfLoadFailure`** · `src/frontend/components/content/pdf/PdfLoadFailure.tsx:17-20` · function · ×1 files · ×1 uses

```tsx
export function PdfLoadFailure({ url, error }: { url: string; error: Error | null })
```

`error` is what react-pdf's `onLoadError` got for `url`.

**`PdfPageSlot`** · `src/frontend/components/content/pdf/PdfPageSlot.tsx:23-200` · constant · ×1 files · ×1 uses

```tsx
export const PdfPageSlot
```

One page's box at its final size. An earlier or low-res picture covers it while it has no sharp drawing.

**`PdfZoomControls`** · `src/frontend/components/content/pdf/PdfZoomControls.tsx:19-93` · function · ×1 files · ×1 uses

```tsx
export function PdfZoomControls({ hostRef, zoom, topInset, pageRightGap, lightPaper, setLightPaper }: {
  hostRef: RefObject<HTMLElement | null>
  zoom: PdfZoom
  topInset: number
  /** Px between the page's right edge and the viewer's. */
  pageRightGap: number
  lightPaper: boolean
  setLightPaper: Dispatch<SetStateAction<boolean>>
})
```

Controls in the page's top-right corner. With a mouse they show while it is near them over `hostRef`, or while the zoom menu is open.

**`clickedWord`** · `src/frontend/components/content/pdf/pdfText.ts:111-140` · function · ×1 files · ×1 uses

```ts
export async function clickedWord(pdfPage: PdfPage, x: number, y: number, selected: SelectedWord): Promise<PdfWord>
```

The `selected` word, or else the word of `pdfPage` nearest the spot `x`, `y` (PDF points from its top-left corner). Empty when nothing is selected and no text lies within a line height.

**`doubleClickedWord`** · `src/frontend/components/content/pdf/pdfText.ts:48-56` · function · ×1 files · ×1 uses

```ts
export function doubleClickedWord(slot: Element, clientX: number): SelectedWord
```

The word a double-click at `clientX` selected in `slot`, empty when the selection is no word or lies elsewhere.

**`openPage`** · `src/frontend/components/content/pdf/pdfLayout.ts:15-22` · function · ×1 files · ×2 uses

```ts
export async function openPage(pdf: PdfDocument, page: number): Promise<PdfPage | null>
```

The 1-based `page` of `pdf`, null when the document was closed meanwhile.

**`pageTop`** · `src/frontend/components/content/pdf/pdfLayout.ts:51-53` · function · ×1 files · ×1 uses

```ts
export function pageTop(aspects: number[], pageWidth: number, page: number): number
```

Top offset of 1-based `page` at `pageWidth`, relative to the first page.

**`pagesHeight`** · `src/frontend/components/content/pdf/pdfLayout.ts:56-58` · function · ×1 files · ×1 uses

```ts
export function pagesHeight(aspects: number[], pageWidth: number): number
```

Height of all pages at `pageWidth`, each with the gap below it.

**`pdfSpotsOf`** · `src/frontend/components/content/pdf/pdfPassages.ts:52-60` · function · ×1 files · ×1 uses

```ts
export function pdfSpotsOf(range: Range): PdfSpot[]
```

The first and the last word of `range`, none when it lies outside the pages.

**`readPageAspect`** · `src/frontend/components/content/pdf/pdfLayout.ts:25-32` · function · ×1 files · ×1 uses

```ts
export async function readPageAspect(pdf: PdfDocument, page: number): Promise<number | null>
```

Height / width of the 1-based `page`, null when it fails to load.

**`revealedY`** · `src/frontend/components/content/pdf/pdfText.ts:36-45` · function · ×1 files · ×1 uses

```ts
export async function revealedY(pdfPage: PdfPage, y: number, words: readonly string[] | undefined): Promise<number>
```

PDF points from the top of `pdfPage` to the middle of its first text item that holds one of `words`, tried in order. Without one `y`, or 0 when `y` lies off the page.

**`scrollTopAfterWidthChange`** · `src/frontend/components/content/pdf/pdfLayout.ts:61-68` · function · ×1 files · ×1 uses

```ts
export function scrollTopAfterWidthChange(scrollTop: number, aspects: number[], previousWidth: number, nextWidth: number): number
```

The `scrollTop` that shows the same spot of the same page once pages are `nextWidth` instead of `previousWidth` px wide.

**`useDevicePixelRatio`** · `src/frontend/components/content/pdf/pdfCanvas.ts:27-29` · function · ×1 files · ×1 uses

```ts
export function useDevicePixelRatio(): number
```

Live `window.devicePixelRatio`, it changes with browser zoom and when moving between monitors.

**`usePdfPageWindow`** · `src/frontend/components/content/pdf/usePdfPageWindow.ts:31-109` · function · ×1 files · ×1 uses

```ts
export function usePdfPageWindow(scrollRef: RefObject<HTMLDivElement | null>, ready: boolean, currentPageRef: RefObject<number>): PdfPageWindow
```

The page window of `scrollRef`. Placeholders render one at a time once `ready`, outward from the page of `currentPageRef`.

**`usePdfZoom`** · `src/frontend/components/content/pdf/usePdfZoom.ts:34-109` · function · ×1 files · ×1 uses

```ts
export function usePdfZoom({ scrollRef, pagesRef, pageAspects, renderWidth }: {
  scrollRef: RefObject<HTMLDivElement | null>
  /** The box of all pages at their stretched size. */
  pagesRef: RefObject<HTMLDivElement | null>
  pageAspects: number[] | null
  renderWidth: number
}): PdfZoom
```

Zoom of the pages in `pagesRef`, which scroll in `scrollRef` and are `renderWidth` px wide at zoom 1.
