# `src/frontend/components/content/pdf/pdfLayout.ts`

Page geometry of the PDF viewer: page sizes, gaps, and where each page starts in the scroll area.

Consumes:
- Page sizes read from the loaded PDF

Provides:
- The offset of any page at a given width, before that page has been drawn
- A scroll position that keeps the same spot of the same page when the page width changes
- The viewer's shared maximum width and gap values

Invariants:
- Page heights are rounded here exactly as the viewer rounds its page boxes, or offsets drift over a long document

Facts:
- The gaps between pages do not scale with the width, so the scroll position cannot simply be multiplied
- A page whose size cannot be read gets the fallback ratio instead of failing the document

## Directory

- [`src/frontend/components/content/pdf/`](../pdf.md)

## Imported by

- [`src/frontend/components/content/PdfViewer.tsx`](../PdfViewer.tsx.md)
- [`src/frontend/components/content/pdf/PdfPageSlot.tsx`](PdfPageSlot.tsx.md)
- [`src/frontend/components/content/pdf/pdfCanvas.ts`](pdfCanvas.ts.md)
- [`src/frontend/components/content/pdf/pdfPageRegions.ts`](pdfPageRegions.ts.md)
- [`src/frontend/components/content/pdf/pdfText.ts`](pdfText.ts.md)
- [`src/frontend/features/latex/LatexPdfPane.tsx`](../../../features/latex/LatexPdfPane.tsx.md)
- [`src/frontend/features/latex/present/PresentationWindow.tsx`](../../../features/latex/present/PresentationWindow.tsx.md)
- [`src/frontend/features/latex/present/PresenterView.tsx`](../../../features/latex/present/PresenterView.tsx.md)
- [`src/frontend/features/latex/present/SlideView.tsx`](../../../features/latex/present/SlideView.tsx.md)
- [`src/frontend/features/latex/present/slideEmbeds.ts`](../../../features/latex/present/slideEmbeds.ts.md)
- [`src/frontend/features/mobile/files/PdfFileView.tsx`](../../../features/mobile/files/PdfFileView.tsx.md)
- [`src/frontend/features/workbench/WorkbenchSplit.tsx`](../../../features/workbench/WorkbenchSplit.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PdfDocument`](#interface-PdfDocument) | type | ×7 | ×13 |  | `src/frontend/components/content/pdf/pdfLayout.ts:3` |
| [`PdfPage`](#interface-PdfPage) | type | ×4 | ×7 |  | `src/frontend/components/content/pdf/pdfLayout.ts:4` |
| [`PAGE_GAP`](#interface-PAGE_GAP) | constant | ×3 | ×3 |  | `src/frontend/components/content/pdf/pdfLayout.ts:8` |
| [`RENDER_WIDTH`](#interface-RENDER_WIDTH) | constant | ×3 | ×4 | Max render width in px, and vertical gap between pages in px. | `src/frontend/components/content/pdf/pdfLayout.ts:7` |
| [`PAGE_SIDE_GAP`](#interface-PAGE_SIDE_GAP) | constant | ×2 | ×2 | Gap left and right of a fitted page. The scroller reserves its scrollbar gutter on both edges, so the page stays… | `src/frontend/components/content/pdf/pdfLayout.ts:10` |
| [`readPageAspects`](#interface-readPageAspects) | function | ×2 | ×2 | Every page's height / width, `fallback` for pages that fail to load. | `src/frontend/components/content/pdf/pdfLayout.ts:13-22` |
| [`pageTop`](#interface-pageTop) | function | ×1 | ×1 | Top offset of 1-based `page` at `pageWidth`, relative to the first page. | `src/frontend/components/content/pdf/pdfLayout.ts:36-38` |
| [`scrollTopAfterWidthChange`](#interface-scrollTopAfterWidthChange) | function | ×1 | ×1 | `scrollTop` re-projected from pages `previousWidth` px wide to `nextWidth`: same page, same fraction within it (the… | `src/frontend/components/content/pdf/pdfLayout.ts:41-48` |

<a id="interface-PdfDocument"></a>

**`PdfDocument`** · `src/frontend/components/content/pdf/pdfLayout.ts:3` · type · ×7 files · ×13 uses

```ts
export type PdfDocument
```

<a id="interface-PdfPage"></a>

**`PdfPage`** · `src/frontend/components/content/pdf/pdfLayout.ts:4` · type · ×4 files · ×7 uses

```ts
export type PdfPage
```

<a id="interface-PAGE_GAP"></a>

**`PAGE_GAP`** · `src/frontend/components/content/pdf/pdfLayout.ts:8` · constant · ×3 files · ×3 uses

```ts
export const PAGE_GAP
```

<a id="interface-RENDER_WIDTH"></a>

**`RENDER_WIDTH`** · `src/frontend/components/content/pdf/pdfLayout.ts:7` · constant · ×3 files · ×4 uses

```ts
export const RENDER_WIDTH
```

Max render width in px, and vertical gap between pages in px.

<a id="interface-PAGE_SIDE_GAP"></a>

**`PAGE_SIDE_GAP`** · `src/frontend/components/content/pdf/pdfLayout.ts:10` · constant · ×2 files · ×2 uses

```ts
export const PAGE_SIDE_GAP
```

Gap left and right of a fitted page. The scroller reserves its scrollbar gutter on both edges, so the page stays centered

<a id="interface-readPageAspects"></a>

**`readPageAspects`** · `src/frontend/components/content/pdf/pdfLayout.ts:13-22` · function · ×2 files · ×2 uses

```ts
export async function readPageAspects(pdf: PdfDocument, fallback: number): Promise<number[]>
```

Every page's height / width, `fallback` for pages that fail to load.

<a id="interface-pageTop"></a>

**`pageTop`** · `src/frontend/components/content/pdf/pdfLayout.ts:36-38` · function · ×1 files · ×1 uses

```ts
export function pageTop(aspects: number[], pageWidth: number, page: number): number
```

Top offset of 1-based `page` at `pageWidth`, relative to the first page.

<a id="interface-scrollTopAfterWidthChange"></a>

**`scrollTopAfterWidthChange`** · `src/frontend/components/content/pdf/pdfLayout.ts:41-48` · function · ×1 files · ×1 uses

```ts
export function scrollTopAfterWidthChange(scrollTop: number, aspects: number[], previousWidth: number, nextWidth: number): number
```

`scrollTop` re-projected from pages `previousWidth` px wide to `nextWidth`: same page, same fraction within it (the gaps do not scale).
