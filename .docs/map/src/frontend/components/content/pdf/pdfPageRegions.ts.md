# `src/frontend/components/content/pdf/pdfPageRegions.ts`

Finds the images and links on a PDF page so theme coloring can spare them.

The viewer lays color over pages to match the app's theme. Figures must keep their true colors and links their link color, so this file locates them and builds the masks that cut them out of those layers.

Consumes:
- A page's drawing operations and its link annotations from pdf.js

Provides:
- Image and link areas as fractions of the page, valid at any zoom
- CSS masks that apply a color layer everywhere except these areas, or only on them

Facts:
- Image masks, often 1-bit text stencils, are not counted as images, so a photo stored that way gets tinted
- An area is an upright bounding box: a rotated image spares its corners too
- With no areas, a mask meant only for areas hides its layer, while a mask with holes leaves the layer whole
- Overlapping areas cancel out in the mask, because the shapes are filled by the even-odd rule

## Directory

- [`src/frontend/components/content/pdf/`](../pdf.md)

## Imports

- [`src/frontend/components/content/pdf/pdfLayout.ts`](pdfLayout.ts.md)

## Imported by

- [`src/frontend/components/content/pdf/PdfPageSlot.tsx`](PdfPageSlot.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PageRegions`](#interface-PageRegions) | interface | ×1 | ×1 |  | `src/frontend/components/content/pdf/pdfPageRegions.ts:9` |
| [`collectImageRects`](#interface-collectImageRects) | function | ×1 | ×1 | Bounding box of every raster image on the page. | `src/frontend/components/content/pdf/pdfPageRegions.ts:12-47` |
| [`collectLinkRects`](#interface-collectLinkRects) | function | ×1 | ×1 | Bounding box of every link annotation on the page. | `src/frontend/components/content/pdf/pdfPageRegions.ts:50-66` |
| [`showInside`](#interface-showInside) | function | ×1 | ×1 | Style that shows a page-wide layer only on `rects`. | `src/frontend/components/content/pdf/pdfPageRegions.ts:75-78` |
| [`showOutside`](#interface-showOutside) | function | ×1 | ×2 | Style that shows a page-wide layer everywhere except on `rects`. | `src/frontend/components/content/pdf/pdfPageRegions.ts:69-72` |
| [`PageRect`](#interface-PageRect) | interface | ×0 | ×0 | A box on a page, in fractions (0 to 1) of the page's width and height. | `src/frontend/components/content/pdf/pdfPageRegions.ts:7` |

<a id="interface-PageRegions"></a>

**`PageRegions`** · `src/frontend/components/content/pdf/pdfPageRegions.ts:9` · interface · ×1 files · ×1 uses

```ts
export interface PageRegions
```

<a id="interface-collectImageRects"></a>

**`collectImageRects`** · `src/frontend/components/content/pdf/pdfPageRegions.ts:12-47` · function · ×1 files · ×1 uses

```ts
export async function collectImageRects(page: PdfPage): Promise<PageRect[]>
```

Bounding box of every raster image on the page.

<a id="interface-collectLinkRects"></a>

**`collectLinkRects`** · `src/frontend/components/content/pdf/pdfPageRegions.ts:50-66` · function · ×1 files · ×1 uses

```ts
export async function collectLinkRects(page: PdfPage): Promise<PageRect[]>
```

Bounding box of every link annotation on the page.

<a id="interface-showInside"></a>

**`showInside`** · `src/frontend/components/content/pdf/pdfPageRegions.ts:75-78` · function · ×1 files · ×1 uses

```ts
export function showInside(rects: PageRect[]): CSSProperties
```

Style that shows a page-wide layer only on `rects`.

<a id="interface-showOutside"></a>

**`showOutside`** · `src/frontend/components/content/pdf/pdfPageRegions.ts:69-72` · function · ×1 files · ×2 uses

```ts
export function showOutside(rects: PageRect[]): CSSProperties | undefined
```

Style that shows a page-wide layer everywhere except on `rects`.

<a id="interface-PageRect"></a>

**`PageRect`** · `src/frontend/components/content/pdf/pdfPageRegions.ts:7` · interface · ×0 files · ×0 uses

```ts
export interface PageRect
```

A box on a page, in fractions (0 to 1) of the page's width and height.
