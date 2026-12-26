# `src/frontend/components/content/passages/shownText.ts`

The text a container shows, with the way between its offsets and DOM ranges: what a passage's anchor is kept against.

## Directory

- [`src/frontend/components/content/passages/`](../passages.md)

## Imported by

- [`src/frontend/components/content/passages/Passages.tsx`](Passages.tsx.md)
- [`src/frontend/components/content/passages/usePassageMarks.ts`](usePassageMarks.ts.md)
- [`src/frontend/components/content/pdf/pdfPassages.ts`](../pdf/pdfPassages.ts.md)
- [`src/frontend/features/editor/diff/DiffSurface.tsx`](../../../features/editor/diff/DiffSurface.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`shownText`](#interface-shownText) | function | ×3 | ×4 |  | `src/frontend/components/content/passages/shownText.ts:9-22` |
| [`wholeWords`](#interface-wholeWords) | function | ×2 | ×2 | `range` with the words it begins and ends in taken whole. | `src/frontend/components/content/passages/shownText.ts:62-69` |
| [`offsetsOf`](#interface-offsetsOf) | function | ×1 | ×1 | The offsets `range` covers, without white space at its ends; null when it covers no text. | `src/frontend/components/content/passages/shownText.ts:25-40` |
| [`rangeAt`](#interface-rangeAt) | function | ×1 | ×1 |  | `src/frontend/components/content/passages/shownText.ts:42-50` |
| [`ShownText`](#interface-ShownText) | interface | ×0 | ×0 |  | `src/frontend/components/content/passages/shownText.ts:7` |

<a id="interface-shownText"></a>

**`shownText`** · `src/frontend/components/content/passages/shownText.ts:9-22` · function · ×3 files · ×4 uses

```ts
export function shownText(root: HTMLElement): ShownText
```

<a id="interface-wholeWords"></a>

**`wholeWords`** · `src/frontend/components/content/passages/shownText.ts:62-69` · function · ×2 files · ×2 uses

```ts
export function wholeWords(range: Range): Range
```

`range` with the words it begins and ends in taken whole.

<a id="interface-offsetsOf"></a>

**`offsetsOf`** · `src/frontend/components/content/passages/shownText.ts:25-40` · function · ×1 files · ×1 uses

```ts
export function offsetsOf({ text, nodes }: ShownText, range: Range): { from: number; to: number } | null
```

The offsets `range` covers, without white space at its ends; null when it covers no text.

<a id="interface-rangeAt"></a>

**`rangeAt`** · `src/frontend/components/content/passages/shownText.ts:42-50` · function · ×1 files · ×1 uses

```ts
export function rangeAt({ nodes }: ShownText, from: number, to: number): Range | null
```

<a id="interface-ShownText"></a>

**`ShownText`** · `src/frontend/components/content/passages/shownText.ts:7` · interface · ×0 files · ×0 uses

```ts
export interface ShownText
```
