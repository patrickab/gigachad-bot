# `src/frontend/features/editor/pdf/annotatedPdfExport.ts`

Draws the annotations of a PDF into its pages as vector shapes, for the annotated download

The viewer keeps ink apart from the PDF, so a downloaded file would lack it. This writes the strokes into a copy where the viewer showed them on the page. A page with ink in its margin is enlarged just enough to show it.

Consumes:
- Strokes in page units with the number of their page
- Stroke outlines as SVG paths in one fixed form: a move, one quadratic curve, then smooth quadratics

Provides:
- The bytes of a PDF with highlights blended under the pen ink
- Pages whose drawn ink, stroke width included, reaches beyond the visible box get a larger crop box and, where needed, media box; other pages keep their boxes

Invariants:
- The coordinate matrix must match how pdf.js displays a page: crop box within media box, and rotation; otherwise ink lands in the wrong place
- The matrix is taken once per page, before the page is enlarged: taken again afterwards it would shift the ink
- The highlight opacity mirrors `.ink-highlight` in globals.css

Facts:
- Outlines are converted to exact cubic curves first, because pdf-lib reflects the control point of smooth quadratics wrongly; a change of the outline form in the drawing library breaks this conversion and the ink's bounds
- Enlarging a cropped page also uncovers original content that the crop box hid in the added area
- Strokes without a page or on a missing page are dropped silently
- A color that is not a six-digit hex value is drawn black
- Import it lazily: it brings in pdf-lib, which the viewer's bundle leaves out

## Directory

- [`src/frontend/features/editor/pdf/`](../pdf.md)

## Imports

- [`src/frontend/features/editor/pdf/pdfInk.ts`](pdfInk.ts.md)
- [`src/frontend/lib/drawing.ts`](../../../lib/drawing.ts.md)

## Imported by

- [`src/frontend/features/editor/pdf/AnnotatedPdfViewer.tsx`](AnnotatedPdfViewer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`annotatedPdfBytes`](#interface-annotatedPdfBytes) | function | ×0 | ×0 | `pdf` with `strokes` drawn into its pages as vector paths, highlights blended under the pen ink. Pages grow to show ink… | `src/frontend/features/editor/pdf/annotatedPdfExport.ts:15-28` |
| [`cubicPath`](#interface-cubicPath) | function | ×0 | ×0 | A stroke outline (`M`, one `Q`, then smooth `T` quadratics, `Z`) as exact cubics: pdf-lib's `T` reflects the control… | `src/frontend/features/editor/pdf/annotatedPdfExport.ts:95-103` |
| [`pageUnitsMatrix`](#interface-pageUnitsMatrix) | function | ×0 | ×0 | Matrix from the space `drawSvgPath` draws in (x right, y up, stroke units from the displayed page's top left) to PDF… | `src/frontend/features/editor/pdf/annotatedPdfExport.ts:124-135` |

<a id="interface-annotatedPdfBytes"></a>

**`annotatedPdfBytes`** · `src/frontend/features/editor/pdf/annotatedPdfExport.ts:15-28` · function · ×0 files · ×0 uses

```ts
export async function annotatedPdfBytes(pdf: ArrayBuffer | Uint8Array, strokes: readonly StrokeData[]): Promise<Uint8Array>
```

`pdf` with `strokes` drawn into its pages as vector paths, highlights blended under the pen ink. Pages grow to show ink in their margins. Strokes without a page or on a missing page are dropped.

<a id="interface-cubicPath"></a>

**`cubicPath`** · `src/frontend/features/editor/pdf/annotatedPdfExport.ts:95-103` · function · ×0 files · ×0 uses

```ts
export function cubicPath(d: string): string
```

A stroke outline (`M`, one `Q`, then smooth `T` quadratics, `Z`) as exact cubics: pdf-lib's `T` reflects the control point wrongly and draws quadratics as approximations.

<a id="interface-pageUnitsMatrix"></a>

**`pageUnitsMatrix`** · `src/frontend/features/editor/pdf/annotatedPdfExport.ts:124-135` · function · ×0 files · ×0 uses

```ts
export function pageUnitsMatrix(page: PDFPage): Matrix
```

Matrix from the space `drawSvgPath` draws in (x right, y up, stroke units from the displayed page's top left) to PDF user space, for the visible box and rotation pdf.js displays.
