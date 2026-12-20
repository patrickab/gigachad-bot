# `src/frontend/features/editor/pdf/annotatedPdfExport.ts`

Bakes PDF annotation ink into the PDF's pages as vector paths, for the annotated PDF download.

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
| [`annotatedPdfBytes`](#interface-annotatedPdfBytes) | function | ×0 | ×0 | `pdf` with `strokes` drawn into its pages as vector paths, highlights blended under the pen ink. Strokes without a page… | `src/frontend/features/editor/pdf/annotatedPdfExport.ts:10-21` |
| [`cubicPath`](#interface-cubicPath) | function | ×0 | ×0 | A stroke outline (`M`, one `Q`, then smooth `T` quadratics, `Z`) as exact cubics: pdf-lib's `T` reflects the control… | `src/frontend/features/editor/pdf/annotatedPdfExport.ts:40-54` |
| [`pageUnitsMatrix`](#interface-pageUnitsMatrix) | function | ×0 | ×0 | Matrix from the space `drawSvgPath` draws in (x right, y up, stroke units from the displayed page's top left) to PDF… | `src/frontend/features/editor/pdf/annotatedPdfExport.ts:59-70` |

<a id="interface-annotatedPdfBytes"></a>

**`annotatedPdfBytes`** · `src/frontend/features/editor/pdf/annotatedPdfExport.ts:10-21` · function · ×0 files · ×0 uses

```ts
export async function annotatedPdfBytes(pdf: ArrayBuffer | Uint8Array, strokes: readonly StrokeData[]): Promise<Uint8Array>
```

`pdf` with `strokes` drawn into its pages as vector paths, highlights blended under the pen ink. Strokes without a page or on a missing page are dropped.

<a id="interface-cubicPath"></a>

**`cubicPath`** · `src/frontend/features/editor/pdf/annotatedPdfExport.ts:40-54` · function · ×0 files · ×0 uses

```ts
export function cubicPath(d: string): string
```

A stroke outline (`M`, one `Q`, then smooth `T` quadratics, `Z`) as exact cubics: pdf-lib's `T` reflects the control point wrongly and draws quadratics as approximations.

<a id="interface-pageUnitsMatrix"></a>

**`pageUnitsMatrix`** · `src/frontend/features/editor/pdf/annotatedPdfExport.ts:59-70` · function · ×0 files · ×0 uses

```ts
export function pageUnitsMatrix(page: PDFPage): [number, number, number, number, number, number]
```

Matrix from the space `drawSvgPath` draws in (x right, y up, stroke units from the displayed page's top left) to PDF user space, for the crop box and rotation pdf.js displays.
