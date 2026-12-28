# `src/frontend/components/content/pdf`

Building blocks of the app's PDF viewer: drawing pages, zooming, theme tinting, finding words, and a small preview.

The scrolling PDF viewer one level up is assembled from these parts, and the LaTeX, workbench and mobile file views use some of them directly. They exist so that long documents scroll and zoom without blank pages while only a few pages are drawn at full quality.

Every page has a box and a known offset before it is drawn (`pdfLayout.ts`): the first page's size stands in for all of them until every page's size is read. While the user scrolls, `usePdfPageWindow.ts` decides which pages are drawn in full and which keep only a small picture, and `PdfPageSlot.tsx` carries that out for one page, showing an older picture until the new drawing is ready. Zooming first stretches the existing pictures and redraws them sharply once it rests. A page reports both a finished and a failed drawing, because the viewer waits for that report before it swaps in a rebuilt document. `pdfPassages.ts` reads the passages a user selects for comments, kept per page because only nearby pages have their text on screen, and `pdf.css` gives the drawn pages their look in each theme.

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
| [`pdf.css`](pdf/pdf.css.md)                         | The look of react-pdf's pages: theme tint, light paper, true colours on slides and links. Imported by the components… |
| [`pdfCanvas.ts`](pdf/pdfCanvas.ts.md)               | Canvas helpers of the PDF viewer: sharp pages at any screen scaling, and small stand-in pictures of pages. |
| [`pdfLayout.ts`](pdf/pdfLayout.ts.md)               | Page geometry of the PDF viewer: page sizes, gaps, and where each page starts in the scroll area. |
| [`pdfPageRegions.ts`](pdf/pdfPageRegions.ts.md)     | Finds the images and links on a PDF page so theme coloring can spare them. |
| [`pdfPassages.ts`](pdf/pdfPassages.ts.md)           | Passages of a PDF for `Passages`: kept per page, as only the pages near the shown one have their text in the DOM. |
| [`pdfText.ts`](pdf/pdfText.ts.md)                   | Translates between spots on a PDF page and its words: which word was double-clicked, and where a word stands. |
| [`pdfjsWorker.ts`](pdf/pdfjsWorker.ts.md)           | Tells the PDF library where to load its background worker and image decoders from. |
| [`usePdfPageWindow.ts`](pdf/usePdfPageWindow.ts.md) | Decides which pages of the PDF viewer are drawn in full, which keep a small picture, and which hold nothing. |
| [`usePdfZoom.ts`](pdf/usePdfZoom.ts.md)             | Zoom of the PDF viewer by buttons, keeping the view's center in place, or Ctrl/Cmd + wheel, keeping the cursor's point. |

## Imports from

- [`src/frontend/components/content/`](../content.md)
- [`src/frontend/components/content/passages/`](passages.md)
- [`src/frontend/components/ui/`](../ui.md)
- [`src/frontend/hooks/`](../../hooks.md)
- [`src/frontend/lib/`](../../lib.md)

## Imported by

- [`src/frontend/components/content/`](../content.md)
- [`src/frontend/features/editor/pdf/`](../../features/editor/pdf.md)
- [`src/frontend/features/latex/`](../../features/latex.md)
- [`src/frontend/features/latex/present/`](../../features/latex/present.md)
- [`src/frontend/features/mobile/files/`](../../features/mobile/files.md)
- [`src/frontend/features/workbench/`](../../features/workbench.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PdfDocument`](pdf/pdfLayout.ts.md#interface-PdfDocument) | type | ×5 | ×11 |  | `src/frontend/components/content/pdf/pdfLayout.ts:3` |
| [`PdfWord`](pdf/pdfText.ts.md#interface-PdfWord) | type | ×3 | ×3 | The word at a double-clicked spot: its `text` (empty when none), the 0-based `offset` of the clicked character in it… | `src/frontend/components/content/pdf/pdfText.ts:13` |
| [`RENDER_WIDTH`](pdf/pdfLayout.ts.md#interface-RENDER_WIDTH) | constant | ×3 | ×4 | Max render width in px, and vertical gap between pages in px. | `src/frontend/components/content/pdf/pdfLayout.ts:7` |
| [`PAGE_GAP`](pdf/pdfLayout.ts.md#interface-PAGE_GAP) | constant | ×2 | ×2 |  | `src/frontend/components/content/pdf/pdfLayout.ts:8` |
| [`PAGE_SIDE_GAP`](pdf/pdfLayout.ts.md#interface-PAGE_SIDE_GAP) | constant | ×2 | ×2 | Gap left and right of a fitted page. The scroller reserves its scrollbar gutter on both edges, so the page stays… | `src/frontend/components/content/pdf/pdfLayout.ts:10` |
| [`PDF_OPTIONS`](pdf/pdfjsWorker.ts.md#interface-PDF_OPTIONS) | constant | ×2 | ×2 | `options` of every react-pdf `Document`: one object, since a changed identity reloads the document. | `src/frontend/components/content/pdf/pdfjsWorker.ts:8` |
| [`PDF_SCOPES`](pdf/pdfPassages.ts.md#interface-PDF_SCOPES) | constant | ×2 | ×2 |  | `src/frontend/components/content/pdf/pdfPassages.ts:22-31` |
| [`readPageAspects`](pdf/pdfLayout.ts.md#interface-readPageAspects) | function | ×2 | ×2 | Every page's height / width, `fallback` for pages that fail to load. | `src/frontend/components/content/pdf/pdfLayout.ts:13-22` |
| [`readPdfPassage`](pdf/pdfPassages.ts.md#interface-readPdfPassage) | function | ×2 | ×2 | The selected text when it lies on one page. | `src/frontend/components/content/pdf/pdfPassages.ts:34-39` |
| [`PdfLoadFailure`](pdf/PdfLoadFailure.tsx.md#interface-PdfLoadFailure) | function | ×1 | ×1 | `error` is what react-pdf's `onLoadError` got for `url`. | `src/frontend/components/content/pdf/PdfLoadFailure.tsx:18-21` |
| [`PdfPageSlot`](pdf/PdfPageSlot.tsx.md#interface-PdfPageSlot) | constant | ×1 | ×1 | One page's box at its final size, its live canvas exists only while `mounted`. | `src/frontend/components/content/pdf/PdfPageSlot.tsx:28-204` |
| [`PdfZoomControls`](pdf/PdfZoomControls.tsx.md#interface-PdfZoomControls) | function | ×1 | ×1 | Zoom out / preset menu / zoom in, plus the light-paper toggle, CONTROLS_PADDING px inside the page's top-right corner. | `src/frontend/components/content/pdf/PdfZoomControls.tsx:21-107` |
| [`clickedWord`](pdf/pdfText.ts.md#interface-clickedWord) | function | ×1 | ×1 | The word at the spot `x`, `y` (PDF points from the top-left corner of *pdfPage*), `selected` or else the page's word… | `src/frontend/components/content/pdf/pdfText.ts:114-143` |
| [`doubleClickedWord`](pdf/pdfText.ts.md#interface-doubleClickedWord) | function | ×1 | ×1 | The word a double-click at `clientX` in `slot` selected in its text layer, empty for a blank, punctuation, too long or… | `src/frontend/components/content/pdf/pdfText.ts:50-58` |
| [`pageTop`](pdf/pdfLayout.ts.md#interface-pageTop) | function | ×1 | ×1 | Top offset of 1-based `page` at `pageWidth`, relative to the first page. | `src/frontend/components/content/pdf/pdfLayout.ts:36-38` |
| [`pdfSpotsOf`](pdf/pdfPassages.ts.md#interface-pdfSpotsOf) | function | ×1 | ×1 | The first and the last word of `range`, where SyncTeX looks up the source. | `src/frontend/components/content/pdf/pdfPassages.ts:53-61` |
| [`revealedY`](pdf/pdfText.ts.md#interface-revealedY) | function | ×1 | ×1 | PDF points down from the top of *pdfPage* to the middle of its first text item holding one of *words*, tried in order,… | `src/frontend/components/content/pdf/pdfText.ts:37-47` |
| [`scrollTopAfterWidthChange`](pdf/pdfLayout.ts.md#interface-scrollTopAfterWidthChange) | function | ×1 | ×1 | `scrollTop` re-projected from pages `previousWidth` px wide to `nextWidth`: same page, same fraction within it (the… | `src/frontend/components/content/pdf/pdfLayout.ts:41-48` |
| [`useDevicePixelRatio`](pdf/pdfCanvas.ts.md#interface-useDevicePixelRatio) | function | ×1 | ×1 | Live `window.devicePixelRatio`, it changes with browser zoom and when moving between monitors. | `src/frontend/components/content/pdf/pdfCanvas.ts:26-28` |
| [`usePdfPageWindow`](pdf/usePdfPageWindow.ts.md#interface-usePdfPageWindow) | function | ×1 | ×1 | Which pages of the scroller hold a canvas or a placeholder, and the one-at-a-time placeholder scheduler. | `src/frontend/components/content/pdf/usePdfPageWindow.ts:35-116` |
| [`usePdfZoom`](pdf/usePdfZoom.ts.md#interface-usePdfZoom) | function | ×1 | ×1 | Zoom of the pages in `scrollRef`, with Ctrl/Cmd + wheel zooming at the cursor. | `src/frontend/components/content/pdf/usePdfZoom.ts:33-84` |

**`PdfDocument`** · `src/frontend/components/content/pdf/pdfLayout.ts:3` · type · ×5 files · ×11 uses

```ts
export type PdfDocument
```

**`PdfWord`** · `src/frontend/components/content/pdf/pdfText.ts:13` · type · ×3 files · ×3 uses

```ts
export type PdfWord
```

The word at a double-clicked spot: its `text` (empty when none), the 0-based `offset` of the clicked character in it and its 0-based `occurrence` among the equal words of its rendered line.

**`RENDER_WIDTH`** · `src/frontend/components/content/pdf/pdfLayout.ts:7` · constant · ×3 files · ×4 uses

```ts
export const RENDER_WIDTH
```

Max render width in px, and vertical gap between pages in px.

**`PAGE_GAP`** · `src/frontend/components/content/pdf/pdfLayout.ts:8` · constant · ×2 files · ×2 uses

```ts
export const PAGE_GAP
```

**`PAGE_SIDE_GAP`** · `src/frontend/components/content/pdf/pdfLayout.ts:10` · constant · ×2 files · ×2 uses

```ts
export const PAGE_SIDE_GAP
```

Gap left and right of a fitted page. The scroller reserves its scrollbar gutter on both edges, so the page stays centered

**`PDF_OPTIONS`** · `src/frontend/components/content/pdf/pdfjsWorker.ts:8` · constant · ×2 files · ×2 uses

```ts
export const PDF_OPTIONS
```

`options` of every react-pdf `Document`: one object, since a changed identity reloads the document.

**`PDF_SCOPES`** · `src/frontend/components/content/pdf/pdfPassages.ts:22-31` · constant · ×2 files · ×2 uses

```ts
export const PDF_SCOPES: PassageScopes
```

**`readPageAspects`** · `src/frontend/components/content/pdf/pdfLayout.ts:13-22` · function · ×2 files · ×2 uses

```ts
export async function readPageAspects(pdf: PdfDocument, fallback: number): Promise<number[]>
```

Every page's height / width, `fallback` for pages that fail to load.

**`readPdfPassage`** · `src/frontend/components/content/pdf/pdfPassages.ts:34-39` · function · ×2 files · ×2 uses

```ts
export function readPdfPassage(range: Range, document: PassageDocument): ReadPassage | null
```

The selected text when it lies on one page.

**`PdfLoadFailure`** · `src/frontend/components/content/pdf/PdfLoadFailure.tsx:18-21` · function · ×1 files · ×1 uses

```tsx
export function PdfLoadFailure({ url, error }: { url: string; error: Error | null })
```

`error` is what react-pdf's `onLoadError` got for `url`.

**`PdfPageSlot`** · `src/frontend/components/content/pdf/PdfPageSlot.tsx:28-204` · constant · ×1 files · ×1 uses

```tsx
export const PdfPageSlot
```

One page's box at its final size, its live canvas exists only while `mounted`.

- `rasterWidth` is the canvas' render width, CSS-scaled to `width` while a zoom settles
- The backup canvas covers the page whenever the live canvas is blank: the last bitmap while re-rasterizing, a placeholder while unmounted
- `keep` pages hold a low-res placeholder, copied from the canvas on unmount or rendered while `rendersPlaceholder`
- `onPlaceholderChange` reports `settled`: a placeholder exists or its render was attempted

**`PdfZoomControls`** · `src/frontend/components/content/pdf/PdfZoomControls.tsx:21-107` · function · ×1 files · ×1 uses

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

Zoom out / preset menu / zoom in, plus the light-paper toggle, CONTROLS_PADDING px inside the page's top-right corner.

- Shows while the pointer moves within CONTROLS_VICINITY px of it over `hostRef`, or while the zoom menu is open

**`clickedWord`** · `src/frontend/components/content/pdf/pdfText.ts:114-143` · function · ×1 files · ×1 uses

```ts
export async function clickedWord(pdfPage: PdfPage, x: number, y: number, selected: SelectedWord): Promise<PdfWord>
```

The word at the spot `x`, `y` (PDF points from the top-left corner of *pdfPage*), `selected` or else the page's word nearest the spot (empty when no text is within a line height), with its occurrence among the equal whole words of the rendered line of the text item nearest the spot and its offset, the selected one or else the character under the spot taking glyphs as equally wide, in code points.

**`doubleClickedWord`** · `src/frontend/components/content/pdf/pdfText.ts:50-58` · function · ×1 files · ×1 uses

```ts
export function doubleClickedWord(slot: Element, clientX: number): SelectedWord
```

The word a double-click at `clientX` in `slot` selected in its text layer, empty for a blank, punctuation, too long or outside selection.

**`pageTop`** · `src/frontend/components/content/pdf/pdfLayout.ts:36-38` · function · ×1 files · ×1 uses

```ts
export function pageTop(aspects: number[], pageWidth: number, page: number): number
```

Top offset of 1-based `page` at `pageWidth`, relative to the first page.

**`pdfSpotsOf`** · `src/frontend/components/content/pdf/pdfPassages.ts:53-61` · function · ×1 files · ×1 uses

```ts
export function pdfSpotsOf(range: Range): PdfSpot[]
```

The first and the last word of `range`, where SyncTeX looks up the source.

**`revealedY`** · `src/frontend/components/content/pdf/pdfText.ts:37-47` · function · ×1 files · ×1 uses

```ts
export async function revealedY(pdfPage: PdfPage, y: number, words: readonly string[] | undefined): Promise<number>
```

PDF points down from the top of *pdfPage* to the middle of its first text item holding one of *words*, tried in order, else *y* on the page, else 0.

**`scrollTopAfterWidthChange`** · `src/frontend/components/content/pdf/pdfLayout.ts:41-48` · function · ×1 files · ×1 uses

```ts
export function scrollTopAfterWidthChange(scrollTop: number, aspects: number[], previousWidth: number, nextWidth: number): number
```

`scrollTop` re-projected from pages `previousWidth` px wide to `nextWidth`: same page, same fraction within it (the gaps do not scale).

**`useDevicePixelRatio`** · `src/frontend/components/content/pdf/pdfCanvas.ts:26-28` · function · ×1 files · ×1 uses

```ts
export function useDevicePixelRatio(): number
```

Live `window.devicePixelRatio`, it changes with browser zoom and when moving between monitors.

**`usePdfPageWindow`** · `src/frontend/components/content/pdf/usePdfPageWindow.ts:35-116` · function · ×1 files · ×1 uses

```ts
export function usePdfPageWindow(scrollRef: RefObject<HTMLDivElement | null>, ready: boolean, currentPageRef: RefObject<number>): PdfPageWindow
```

Which pages of the scroller hold a canvas or a placeholder, and the one-at-a-time placeholder scheduler.

- `ready`: the pages are laid out, placeholders may render
- `currentPageRef`: the page placeholders render outward from

**`usePdfZoom`** · `src/frontend/components/content/pdf/usePdfZoom.ts:33-84` · function · ×1 files · ×1 uses

```ts
export function usePdfZoom(scrollRef: RefObject<HTMLDivElement | null>): PdfZoom
```

Zoom of the pages in `scrollRef`, with Ctrl/Cmd + wheel zooming at the cursor.
