# `src/frontend/components/content/pdf/pdfPassages.ts`

Passages of a PDF for `Passages`: kept per page, as only the pages near the shown one have their text in the DOM.

## Directory

- [`src/frontend/components/content/pdf/`](../pdf.md)

## Imports

- [`src/frontend/components/content/passages/Passages.tsx`](../passages/Passages.tsx.md)
- [`src/frontend/components/content/passages/passage.ts`](../passages/passage.ts.md)
- [`src/frontend/components/content/passages/shownText.ts`](../passages/shownText.ts.md)

## Imported by

- [`src/frontend/features/editor/pdf/PdfAssistant.tsx`](../../../features/editor/pdf/PdfAssistant.tsx.md)
- [`src/frontend/features/latex/LatexComments.tsx`](../../../features/latex/LatexComments.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PDF_SCOPES`](#interface-PDF_SCOPES) | constant | ×2 | ×2 |  | `src/frontend/components/content/pdf/pdfPassages.ts:22-31` |
| [`readPdfPassage`](#interface-readPdfPassage) | function | ×2 | ×2 | The selected text when it lies on one page. | `src/frontend/components/content/pdf/pdfPassages.ts:34-39` |
| [`pdfSpotsOf`](#interface-pdfSpotsOf) | function | ×1 | ×1 | The first and the last word of `range`, where SyncTeX looks up the source. | `src/frontend/components/content/pdf/pdfPassages.ts:53-61` |
| [`PdfSpot`](#interface-PdfSpot) | interface | ×0 | ×0 | A spot on a page in PDF points from its top-left corner, with the word there. | `src/frontend/components/content/pdf/pdfPassages.ts:42` |

<a id="interface-PDF_SCOPES"></a>

**`PDF_SCOPES`** · `src/frontend/components/content/pdf/pdfPassages.ts:22-31` · constant · ×2 files · ×2 uses

```ts
export const PDF_SCOPES: PassageScopes
```

<a id="interface-readPdfPassage"></a>

**`readPdfPassage`** · `src/frontend/components/content/pdf/pdfPassages.ts:34-39` · function · ×2 files · ×2 uses

```ts
export function readPdfPassage(range: Range, document: PassageDocument): ReadPassage | null
```

The selected text when it lies on one page.

<a id="interface-pdfSpotsOf"></a>

**`pdfSpotsOf`** · `src/frontend/components/content/pdf/pdfPassages.ts:53-61` · function · ×1 files · ×1 uses

```ts
export function pdfSpotsOf(range: Range): PdfSpot[]
```

The first and the last word of `range`, where SyncTeX looks up the source.

<a id="interface-PdfSpot"></a>

**`PdfSpot`** · `src/frontend/components/content/pdf/pdfPassages.ts:42` · interface · ×0 files · ×0 uses

```ts
export interface PdfSpot
```

A spot on a page in PDF points from its top-left corner, with the word there.
