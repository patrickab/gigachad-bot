# `src/frontend/components/content/pdf/pdfText.ts`

?

## Directory

- [`src/frontend/components/content/pdf/`](../pdf.md)

## Imports

- [`src/frontend/components/content/pdf/pdfLayout.ts`](pdfLayout.ts.md)

## Imported by

- [`src/frontend/components/content/PdfViewer.tsx`](../PdfViewer.tsx.md)
- [`src/frontend/features/latex/LatexPdfPane.tsx`](../../../features/latex/LatexPdfPane.tsx.md)
- [`src/frontend/features/latex/useSynctex.ts`](../../../features/latex/useSynctex.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PdfWord`](#interface-PdfWord) | type | ×3 | ×3 | The word at a double-clicked spot: its `text` (empty when none), the 0-based `offset` of the clicked character in it… | `src/frontend/components/content/pdf/pdfText.ts:13` |
| [`clickedWord`](#interface-clickedWord) | function | ×1 | ×1 | The word at the spot `x`, `y` (PDF points from the top-left corner of *pdfPage*), `selected` or else the page's word… | `src/frontend/components/content/pdf/pdfText.ts:114-143` |
| [`doubleClickedWord`](#interface-doubleClickedWord) | function | ×1 | ×1 | The word a double-click at `clientX` in `slot` selected in its text layer, empty for a blank, punctuation, too long or… | `src/frontend/components/content/pdf/pdfText.ts:50-58` |
| [`revealedY`](#interface-revealedY) | function | ×1 | ×1 | PDF points down from the top of *pdfPage* to the middle of its first text item holding one of *words*, tried in order,… | `src/frontend/components/content/pdf/pdfText.ts:37-47` |
| [`SelectedWord`](#interface-SelectedWord) | type | ×0 | ×0 | The word a double-click selected and the offset in it of the clicked character, null when the browser measured none. | `src/frontend/components/content/pdf/pdfText.ts:18` |

<a id="interface-PdfWord"></a>

**`PdfWord`** · `src/frontend/components/content/pdf/pdfText.ts:13` · type · ×3 files · ×3 uses

```ts
export type PdfWord
```

The word at a double-clicked spot: its `text` (empty when none), the 0-based `offset` of the clicked character in it and its 0-based `occurrence` among the equal words of its rendered line.

<a id="interface-clickedWord"></a>

**`clickedWord`** · `src/frontend/components/content/pdf/pdfText.ts:114-143` · function · ×1 files · ×1 uses

```ts
export async function clickedWord(pdfPage: PdfPage, x: number, y: number, selected: SelectedWord): Promise<PdfWord>
```

The word at the spot `x`, `y` (PDF points from the top-left corner of *pdfPage*), `selected` or else the page's word nearest the spot (empty when no text is within a line height), with its occurrence among the equal whole words of the rendered line of the text item nearest the spot and its offset, the selected one or else the character under the spot taking glyphs as equally wide, in code points.

<a id="interface-doubleClickedWord"></a>

**`doubleClickedWord`** · `src/frontend/components/content/pdf/pdfText.ts:50-58` · function · ×1 files · ×1 uses

```ts
export function doubleClickedWord(slot: Element, clientX: number): SelectedWord
```

The word a double-click at `clientX` in `slot` selected in its text layer, empty for a blank, punctuation, too long or outside selection.

<a id="interface-revealedY"></a>

**`revealedY`** · `src/frontend/components/content/pdf/pdfText.ts:37-47` · function · ×1 files · ×1 uses

```ts
export async function revealedY(pdfPage: PdfPage, y: number, words: readonly string[] | undefined): Promise<number>
```

PDF points down from the top of *pdfPage* to the middle of its first text item holding one of *words*, tried in order, else *y* on the page, else 0.

<a id="interface-SelectedWord"></a>

**`SelectedWord`** · `src/frontend/components/content/pdf/pdfText.ts:18` · type · ×0 files · ×0 uses

```ts
export type SelectedWord
```

The word a double-click selected and the offset in it of the clicked character, null when the browser measured none.
