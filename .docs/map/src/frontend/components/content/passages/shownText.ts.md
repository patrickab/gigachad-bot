# `src/frontend/components/content/passages/shownText.ts`

Reads the text a container shows and converts between text offsets and selections in the page.

Provides:
- The visible text without buttons, editor controls, KaTeX's hidden copy and passage UI
- Offsets of a range, a range for offsets, and widening a range to whole words

Facts:
- Comment anchors are offsets and quotes in this text, so changing what is skipped moves where stored comments are found

## Directory

- [`src/frontend/components/content/passages/`](../passages.md)

## Imported by

- [`src/frontend/components/content/markdown/selectionToMarkdown.ts`](../markdown/selectionToMarkdown.ts.md)
- [`src/frontend/components/content/passages/Passages.tsx`](Passages.tsx.md)
- [`src/frontend/components/content/passages/passageText.ts`](passageText.ts.md)
- [`src/frontend/components/content/passages/usePassageMarks.ts`](usePassageMarks.ts.md)
- [`src/frontend/components/content/pdf/pdfPassages.ts`](../pdf/pdfPassages.ts.md)
- [`src/frontend/features/conversation/answerPassage.ts`](../../../features/conversation/answerPassage.ts.md)
- [`src/frontend/features/editor/diff/DiffSurface.tsx`](../../../features/editor/diff/DiffSurface.tsx.md)
- [`src/frontend/features/factory/panel/BrainstormDocument.tsx`](../../../features/factory/panel/BrainstormDocument.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`elementOf`](#interface-elementOf) | constant | ×5 | ×7 | `node` itself, or the element around a text. | `src/frontend/components/content/passages/shownText.ts:7` |
| [`shownText`](#interface-shownText) | function | ×3 | ×4 |  | `src/frontend/components/content/passages/shownText.ts:12-25` |
| [`wholeWords`](#interface-wholeWords) | function | ×2 | ×2 | `range` with the words it begins and ends in taken whole. | `src/frontend/components/content/passages/shownText.ts:65-72` |
| [`offsetsOf`](#interface-offsetsOf) | function | ×1 | ×1 | The offsets `range` covers, without white space at its ends; null when it covers no text. | `src/frontend/components/content/passages/shownText.ts:28-43` |
| [`rangeAt`](#interface-rangeAt) | function | ×1 | ×1 |  | `src/frontend/components/content/passages/shownText.ts:45-53` |
| [`ShownText`](#interface-ShownText) | interface | ×0 | ×0 |  | `src/frontend/components/content/passages/shownText.ts:10` |

<a id="interface-elementOf"></a>

**`elementOf`** · `src/frontend/components/content/passages/shownText.ts:7` · constant · ×5 files · ×7 uses

```ts
export const elementOf
```

`node` itself, or the element around a text.

<a id="interface-shownText"></a>

**`shownText`** · `src/frontend/components/content/passages/shownText.ts:12-25` · function · ×3 files · ×4 uses

```ts
export function shownText(root: HTMLElement): ShownText
```

<a id="interface-wholeWords"></a>

**`wholeWords`** · `src/frontend/components/content/passages/shownText.ts:65-72` · function · ×2 files · ×2 uses

```ts
export function wholeWords(range: Range): Range
```

`range` with the words it begins and ends in taken whole.

<a id="interface-offsetsOf"></a>

**`offsetsOf`** · `src/frontend/components/content/passages/shownText.ts:28-43` · function · ×1 files · ×1 uses

```ts
export function offsetsOf({ text, nodes }: ShownText, range: Range): { from: number; to: number } | null
```

The offsets `range` covers, without white space at its ends; null when it covers no text.

<a id="interface-rangeAt"></a>

**`rangeAt`** · `src/frontend/components/content/passages/shownText.ts:45-53` · function · ×1 files · ×1 uses

```ts
export function rangeAt({ nodes }: ShownText, from: number, to: number): Range | null
```

<a id="interface-ShownText"></a>

**`ShownText`** · `src/frontend/components/content/passages/shownText.ts:10` · interface · ×0 files · ×0 uses

```ts
export interface ShownText
```
