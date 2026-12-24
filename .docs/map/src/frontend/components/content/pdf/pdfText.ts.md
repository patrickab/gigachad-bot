# `src/frontend/components/content/pdf/pdfText.ts`

Translates between spots on a PDF page and its words: which word was double-clicked, and where a word stands.

The PDF viewer uses it in both directions: to say exactly which word a reader double-clicked, and to find the line to scroll to when asked to reveal a word.

Consumes:
- The page's text items from pdf.js, whose positions it converts to points from the page's top-left corner
- The browser's text selection made by the double click

Provides:
- The clicked word with the clicked character's position in it and its count among equal words on the same line
- The height on the page of the first text holding one of the wanted words, else the given spot, or the page's top when that spot lies outside the page

Invariants:
- The browser selection must be read synchronously in the double-click event, before any await

Facts:
- The character offset is counted in code points, not in UTF-16 units
- When the browser selected no word, the page's word nearest the spot is taken, but only within one line height
- Without measured glyphs the position in a line assumes equally wide characters, so it is an estimate
- Selections longer than 64 characters are not taken as a word
- Text pieces on one baseline are joined into a line, with a space only where their gap is wider than a kern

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
