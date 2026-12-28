# `src/frontend/features/editor/pdf/annotatedPdfExport.ts`

Draws the annotations of a PDF into its pages as vector shapes, for the annotated download

The viewer keeps ink apart from the PDF, so a downloaded file would lack it. This writes the strokes into a copy where the viewer showed them on the page. A page with ink in its margin is enlarged just enough to show it.

Consumes:
- Strokes in page units with the number of their page
- Stroke outlines as SVG paths in one fixed form: a move, one quadratic curve, then smooth quadratics
- The highlighter opacity of `lib/drawing.ts`, which the screen's ink uses too

Provides:
- The bytes of a PDF with highlights blended under the pen ink
- Pages whose drawn ink, stroke width included, reaches beyond the visible box get a larger crop box and, where needed, media box; other pages keep their boxes

Invariants:
- The coordinate matrix must match how pdf.js displays a page: crop box within media box, and rotation; otherwise ink lands in the wrong place
- The matrix is taken once per page, before the page is enlarged: taken again afterwards it would shift the ink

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
| [`annotatedPdfBytes`](#interface-annotatedPdfBytes) | function | ×0 | ×0 | `pdf` with `strokes` drawn in. Pages grow to show ink in their margins; strokes without an existing page are dropped. | `src/frontend/features/editor/pdf/annotatedPdfExport.ts:11-25` |
| [`cubicPath`](#interface-cubicPath) | function | ×0 | ×0 | pdf-lib reflects the control point of `T` wrongly and only approximates quadratics, so the outline is drawn as cubics | `src/frontend/features/editor/pdf/annotatedPdfExport.ts:91-99` |
| [`pageUnitsMatrix`](#interface-pageUnitsMatrix) | function | ×0 | ×0 | From `drawSvgPath`'s space (stroke units from the displayed page's top left, y up) to PDF user space. | `src/frontend/features/editor/pdf/annotatedPdfExport.ts:119-130` |

<a id="interface-annotatedPdfBytes"></a>

**`annotatedPdfBytes`** · `src/frontend/features/editor/pdf/annotatedPdfExport.ts:11-25` · function · ×0 files · ×0 uses

```ts
export async function annotatedPdfBytes(pdf: ArrayBuffer | Uint8Array, strokes: readonly StrokeData[]): Promise<Uint8Array>
```

`pdf` with `strokes` drawn in. Pages grow to show ink in their margins; strokes without an existing page are dropped.

<a id="interface-cubicPath"></a>

**`cubicPath`** · `src/frontend/features/editor/pdf/annotatedPdfExport.ts:91-99` · function · ×0 files · ×0 uses

```ts
export function cubicPath(d: string): string
```

pdf-lib reflects the control point of `T` wrongly and only approximates quadratics, so the outline is drawn as cubics

<a id="interface-pageUnitsMatrix"></a>

**`pageUnitsMatrix`** · `src/frontend/features/editor/pdf/annotatedPdfExport.ts:119-130` · function · ×0 files · ×0 uses

```ts
export function pageUnitsMatrix(page: PDFPage): Matrix
```

From `drawSvgPath`'s space (stroke units from the displayed page's top left, y up) to PDF user space.
