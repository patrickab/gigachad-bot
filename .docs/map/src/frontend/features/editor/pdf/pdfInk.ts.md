# `src/frontend/features/editor/pdf/pdfInk.ts`

Coordinates of PDF annotations: which page a stroke belongs to and where on that page

Shared by the annotating viewer and the annotated download, so that both place ink the same way at any zoom.

Consumes:
- The canvas's A4 width as the width of every PDF page in stroke units

Provides:
- Strokes grouped by page, pointer positions in page units, and the page a new stroke belongs to
- The file name of an annotated download

Invariants:
- Stored strokes are in page units: changing the unit width moves and rescales every saved annotation

Facts:
- Every page counts as equally wide whatever its real size, so pen widths look the same as on a canvas
- Points may lie outside the page, which is how margin notes are stored
- Strokes without a page form a group of their own under undefined

## Directory

- [`src/frontend/features/editor/pdf/`](../pdf.md)

## Imports

- [`src/frontend/lib/domain/canvasDocument.ts`](../../../lib/domain/canvasDocument.ts.md)
- [`src/frontend/lib/drawing.ts`](../../../lib/drawing.ts.md)

## Imported by

- [`src/frontend/features/editor/pdf/AnnotatedPdfViewer.tsx`](AnnotatedPdfViewer.tsx.md)
- [`src/frontend/features/editor/pdf/annotatedPdfExport.ts`](annotatedPdfExport.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PAGE_UNITS`](#interface-PAGE_UNITS) | constant | ×2 | ×3 | Page width in stroke units, so canvas pen widths look the same on a page. | `src/frontend/features/editor/pdf/pdfInk.ts:5` |
| [`strokesByPage`](#interface-strokesByPage) | function | ×2 | ×3 | Strokes grouped by the PDF page they are anchored to, in first-seen order. Strokes carry page units, points may lie… | `src/frontend/features/editor/pdf/pdfInk.ts:8-16` |
| [`PageBox`](#interface-PageBox) | interface | ×1 | ×1 |  | `src/frontend/features/editor/pdf/pdfInk.ts:18-21` |
| [`annotatedFileName`](#interface-annotatedFileName) | function | ×1 | ×1 | Download name of a PDF with its annotations: `notes/paper.pdf` -> `paper-annotated.pdf`. | `src/frontend/features/editor/pdf/pdfInk.ts:51-54` |
| [`pageAt`](#interface-pageAt) | function | ×1 | ×1 | Page a stroke starting at the pointer belongs to. | `src/frontend/features/editor/pdf/pdfInk.ts:28-42` |
| [`toPagePoint`](#interface-toPagePoint) | function | ×1 | ×4 | Client point in page units of the page drawn at `rect`. | `src/frontend/features/editor/pdf/pdfInk.ts:45-48` |

<a id="interface-PAGE_UNITS"></a>

**`PAGE_UNITS`** · `src/frontend/features/editor/pdf/pdfInk.ts:5` · constant · ×2 files · ×3 uses

```ts
export const PAGE_UNITS
```

Page width in stroke units, so canvas pen widths look the same on a page.

<a id="interface-strokesByPage"></a>

**`strokesByPage`** · `src/frontend/features/editor/pdf/pdfInk.ts:8-16` · function · ×2 files · ×3 uses

```ts
export function strokesByPage(strokes: StrokeData[]): Map<number | undefined, StrokeData[]>
```

Strokes grouped by the PDF page they are anchored to, in first-seen order. Strokes carry page units, points may lie outside the page (margin notes).

<a id="interface-PageBox"></a>

**`PageBox`** · `src/frontend/features/editor/pdf/pdfInk.ts:18-21` · interface · ×1 files · ×1 uses

```ts
export interface PageBox
```

<a id="interface-annotatedFileName"></a>

**`annotatedFileName`** · `src/frontend/features/editor/pdf/pdfInk.ts:51-54` · function · ×1 files · ×1 uses

```ts
export function annotatedFileName(path: string): string
```

Download name of a PDF with its annotations: `notes/paper.pdf` -> `paper-annotated.pdf`.

<a id="interface-pageAt"></a>

**`pageAt`** · `src/frontend/features/editor/pdf/pdfInk.ts:28-42` · function · ×1 files · ×1 uses

```ts
export function pageAt(pages: PageBox[], clientX: number, clientY: number, insideOnly: boolean): PageBox | null
```

Page a stroke starting at the pointer belongs to.

- `insideOnly` -> only a page under the pointer, else null
- Otherwise the page spanning the pointer's height, else the vertically nearest one (margins and gaps)

<a id="interface-toPagePoint"></a>

**`toPagePoint`** · `src/frontend/features/editor/pdf/pdfInk.ts:45-48` · function · ×1 files · ×4 uses

```ts
export function toPagePoint(rect: DOMRect, clientX: number, clientY: number): [number, number]
```

Client point in page units of the page drawn at `rect`.
