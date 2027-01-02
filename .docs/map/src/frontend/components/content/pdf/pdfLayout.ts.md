# `src/frontend/components/content/pdf/pdfLayout.ts`

Page geometry of the PDF viewer: page sizes, gaps, and where each page starts in the scroll area.

Consumes:
- Pages and their sizes read from the loaded PDF

Provides:
- The offset of any page at a given width, before that page has been drawn
- A scroll position that keeps the same spot of the same page when the page width changes
- Opening a page or reading its size without failing on a document that was closed meanwhile or a page that does not load
- The viewer's shared maximum width and gap values

Invariants:
- Page heights are rounded here exactly as the viewer rounds its page boxes, or offsets drift over a long document

Facts:
- The gaps between pages do not scale with the width, so the scroll position cannot simply be multiplied
- A page whose size cannot be read gets the fallback ratio instead of failing the document
- Opening a page answers null only for a closed document; other errors are thrown

## Directory

- [`src/frontend/components/content/pdf/`](../pdf.md)

## Imported by

- [`src/frontend/components/content/PdfViewer.tsx`](../PdfViewer.tsx.md)
- [`src/frontend/components/content/pdf/PdfPageSlot.tsx`](PdfPageSlot.tsx.md)
- [`src/frontend/components/content/pdf/pdfCanvas.ts`](pdfCanvas.ts.md)
- [`src/frontend/components/content/pdf/pdfPageRegions.ts`](pdfPageRegions.ts.md)
- [`src/frontend/components/content/pdf/pdfText.ts`](pdfText.ts.md)
- [`src/frontend/components/content/pdf/usePdfZoom.ts`](usePdfZoom.ts.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasAttachmentWindow.tsx`](../../../features/editor/canvas/attachments/CanvasAttachmentWindow.tsx.md)
- [`src/frontend/features/latex/LatexPdfPane.tsx`](../../../features/latex/LatexPdfPane.tsx.md)
- [`src/frontend/features/latex/present/PresentationWindow.tsx`](../../../features/latex/present/PresentationWindow.tsx.md)
- [`src/frontend/features/latex/present/PresenterView.tsx`](../../../features/latex/present/PresenterView.tsx.md)
- [`src/frontend/features/latex/present/SlideView.tsx`](../../../features/latex/present/SlideView.tsx.md)
- [`src/frontend/features/latex/present/slideEmbeds.ts`](../../../features/latex/present/slideEmbeds.ts.md)
- [`src/frontend/features/workbench/WorkbenchSplit.tsx`](../../../features/workbench/WorkbenchSplit.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PdfDocument`](#interface-PdfDocument) | type | ×7 | ×13 |  | `src/frontend/components/content/pdf/pdfLayout.ts:4` |
| [`PdfPage`](#interface-PdfPage) | type | ×4 | ×7 |  | `src/frontend/components/content/pdf/pdfLayout.ts:5` |
| [`RENDER_WIDTH`](#interface-RENDER_WIDTH) | constant | ×4 | ×5 | Widest a page draws at zoom 1, in px. | `src/frontend/components/content/pdf/pdfLayout.ts:8` |
| [`PAGE_GAP`](#interface-PAGE_GAP) | constant | ×3 | ×3 | Px between two pages. | `src/frontend/components/content/pdf/pdfLayout.ts:10` |
| [`PAGE_SIDE_GAP`](#interface-PAGE_SIDE_GAP) | constant | ×2 | ×2 | Px left and right of a fitted page. | `src/frontend/components/content/pdf/pdfLayout.ts:12` |
| [`readPageAspects`](#interface-readPageAspects) | function | ×2 | ×2 | Every page's height / width, `fallback` for pages that fail to load. | `src/frontend/components/content/pdf/pdfLayout.ts:35-37` |
| [`scrollTopAfterWidthChange`](#interface-scrollTopAfterWidthChange) | function | ×2 | ×2 | The `scrollTop` that shows the same spot of the same page once pages are `nextWidth` instead of `previousWidth` px wide. | `src/frontend/components/content/pdf/pdfLayout.ts:61-68` |
| [`openPage`](#interface-openPage) | function | ×1 | ×2 | The 1-based `page` of `pdf`, null when the document was closed meanwhile. | `src/frontend/components/content/pdf/pdfLayout.ts:15-22` |
| [`pageTop`](#interface-pageTop) | function | ×1 | ×1 | Top offset of 1-based `page` at `pageWidth`, relative to the first page. | `src/frontend/components/content/pdf/pdfLayout.ts:51-53` |
| [`pagesHeight`](#interface-pagesHeight) | function | ×1 | ×1 | Height of all pages at `pageWidth`, each with the gap below it. | `src/frontend/components/content/pdf/pdfLayout.ts:56-58` |
| [`readPageAspect`](#interface-readPageAspect) | function | ×1 | ×1 | Height / width of the 1-based `page`, null when it fails to load. | `src/frontend/components/content/pdf/pdfLayout.ts:25-32` |

<a id="interface-PdfDocument"></a>

**`PdfDocument`** · `src/frontend/components/content/pdf/pdfLayout.ts:4` · type · ×7 files · ×13 uses

```ts
export type PdfDocument
```

<a id="interface-PdfPage"></a>

**`PdfPage`** · `src/frontend/components/content/pdf/pdfLayout.ts:5` · type · ×4 files · ×7 uses

```ts
export type PdfPage
```

<a id="interface-RENDER_WIDTH"></a>

**`RENDER_WIDTH`** · `src/frontend/components/content/pdf/pdfLayout.ts:8` · constant · ×4 files · ×5 uses

```ts
export const RENDER_WIDTH
```

Widest a page draws at zoom 1, in px.

<a id="interface-PAGE_GAP"></a>

**`PAGE_GAP`** · `src/frontend/components/content/pdf/pdfLayout.ts:10` · constant · ×3 files · ×3 uses

```ts
export const PAGE_GAP
```

Px between two pages.

<a id="interface-PAGE_SIDE_GAP"></a>

**`PAGE_SIDE_GAP`** · `src/frontend/components/content/pdf/pdfLayout.ts:12` · constant · ×2 files · ×2 uses

```ts
export const PAGE_SIDE_GAP
```

Px left and right of a fitted page.

<a id="interface-readPageAspects"></a>

**`readPageAspects`** · `src/frontend/components/content/pdf/pdfLayout.ts:35-37` · function · ×2 files · ×2 uses

```ts
export async function readPageAspects(pdf: PdfDocument, fallback: number): Promise<number[]>
```

Every page's height / width, `fallback` for pages that fail to load.

<a id="interface-scrollTopAfterWidthChange"></a>

**`scrollTopAfterWidthChange`** · `src/frontend/components/content/pdf/pdfLayout.ts:61-68` · function · ×2 files · ×2 uses

```ts
export function scrollTopAfterWidthChange(scrollTop: number, aspects: number[], previousWidth: number, nextWidth: number): number
```

The `scrollTop` that shows the same spot of the same page once pages are `nextWidth` instead of `previousWidth` px wide.

<a id="interface-openPage"></a>

**`openPage`** · `src/frontend/components/content/pdf/pdfLayout.ts:15-22` · function · ×1 files · ×2 uses

```ts
export async function openPage(pdf: PdfDocument, page: number): Promise<PdfPage | null>
```

The 1-based `page` of `pdf`, null when the document was closed meanwhile.

<a id="interface-pageTop"></a>

**`pageTop`** · `src/frontend/components/content/pdf/pdfLayout.ts:51-53` · function · ×1 files · ×1 uses

```ts
export function pageTop(aspects: number[], pageWidth: number, page: number): number
```

Top offset of 1-based `page` at `pageWidth`, relative to the first page.

<a id="interface-pagesHeight"></a>

**`pagesHeight`** · `src/frontend/components/content/pdf/pdfLayout.ts:56-58` · function · ×1 files · ×1 uses

```ts
export function pagesHeight(aspects: number[], pageWidth: number): number
```

Height of all pages at `pageWidth`, each with the gap below it.

<a id="interface-readPageAspect"></a>

**`readPageAspect`** · `src/frontend/components/content/pdf/pdfLayout.ts:25-32` · function · ×1 files · ×1 uses

```ts
export async function readPageAspect(pdf: PdfDocument, page: number): Promise<number | null>
```

Height / width of the 1-based `page`, null when it fails to load.
