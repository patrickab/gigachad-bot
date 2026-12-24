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
| [`PageRegions`](#interface-PageRegions) | interface | ×1 | ×1 |  | `src/frontend/components/content/pdf/pdfPageRegions.ts:8` |
| [`collectImageRects`](#interface-collectImageRects) | function | ×1 | ×1 | Walk a page's operator list and return the bounding box of every raster image (XObject / inline image). Used to punch… | `src/frontend/components/content/pdf/pdfPageRegions.ts:14-48` |
| [`collectLinkRects`](#interface-collectLinkRects) | function | ×1 | ×1 | Bounding box of every link annotation, so link text keeps the PDF's own link color. | `src/frontend/components/content/pdf/pdfPageRegions.ts:51-67` |
| [`rectMask`](#interface-rectMask) | function | ×1 | ×3 | CSS mask for a page-wide color layer: `holes` -> layer everywhere except `rects`, else -> layer only on `rects`. | `src/frontend/components/content/pdf/pdfPageRegions.ts:70-77` |
| [`ImageRect`](#interface-ImageRect) | interface | ×0 | ×0 | image bbox as fractions of the page (0..1), so it survives zoom/width changes | `src/frontend/components/content/pdf/pdfPageRegions.ts:6` |

<a id="interface-PageRegions"></a>

**`PageRegions`** · `src/frontend/components/content/pdf/pdfPageRegions.ts:8` · interface · ×1 files · ×1 uses

```ts
export interface PageRegions
```

<a id="interface-collectImageRects"></a>

**`collectImageRects`** · `src/frontend/components/content/pdf/pdfPageRegions.ts:14-48` · function · ×1 files · ×1 uses

```ts
export async function collectImageRects(page: PdfPage): Promise<ImageRect[]>
```

Walk a page's operator list and return the bounding box of every raster image
(XObject / inline image). Used to punch images out of the theme color layers (and
the dark-mode invert) so figures keep their true colors. ponytail: skips image *masks* (often 1-bit text
stencils); add OPS.paintImageMaskXObject if photos render as masks somewhere.

<a id="interface-collectLinkRects"></a>

**`collectLinkRects`** · `src/frontend/components/content/pdf/pdfPageRegions.ts:51-67` · function · ×1 files · ×1 uses

```ts
export async function collectLinkRects(page: PdfPage): Promise<ImageRect[]>
```

Bounding box of every link annotation, so link text keeps the PDF's own link color.

<a id="interface-rectMask"></a>

**`rectMask`** · `src/frontend/components/content/pdf/pdfPageRegions.ts:70-77` · function · ×1 files · ×3 uses

```ts
export function rectMask(rects: ImageRect[], holes: boolean): CSSProperties | undefined
```

CSS mask for a page-wide color layer: `holes` -> layer everywhere except `rects`, else -> layer only on `rects`.

<a id="interface-ImageRect"></a>

**`ImageRect`** · `src/frontend/components/content/pdf/pdfPageRegions.ts:6` · interface · ×0 files · ×0 uses

```ts
export interface ImageRect
```

image bbox as fractions of the page (0..1), so it survives zoom/width changes
