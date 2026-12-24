# `src/frontend/features/conversation/useTextHighlights.ts`

Highlights search hits in a conversation's rendered text and scrolls to the one being shown.

Search in the chat and in agent threads uses it to mark every hit and set the current one apart. It paints through the browser's CSS Custom Highlight API, so the rendered messages are not modified.

Consumes:
- A matcher that turns a query into hit positions in a text
- An attribute on the elements whose text is searched; its value names a text such as a message
- Highlight styles in globals.css, for the given name and for that name with the suffix -current

Provides:
- Hits repainted at most every 150 ms as the text changes, and removed with the highlight
- The range of the current hit, or null when the text is not rendered the way the caller counted it

Invariants:
- The matcher must be a module-level function: the effect depends on its identity
- The current hit is addressed by its position among all hits of the elements sharing one attribute value, in document order, so the caller must count hits the same way

State:
- The painted ranges live in the browser's page-wide highlight registry under the highlight's name

Facts:
- Text in buttons, navigation and KaTeX output is skipped, because the stored text does not hold it
- Matching runs per text node, so a phrase split by formatting is not found and later hits of that text shift; a jump then lands near the hit, or gets no range when fewer hits are rendered than the caller counted
- Without the browser API nothing is painted, but finding and scrolling to a hit still work
- Scrolling is instant because a smooth scroll would race the loading of an earlier page of turns

## Directory

- [`src/frontend/features/conversation/`](../conversation.md)

## Imported by

- [`src/frontend/features/chat/ChatContainer.tsx`](../chat/ChatContainer.tsx.md)
- [`src/frontend/features/pi/searchFocus.ts`](../pi/searchFocus.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TextHighlight`](#interface-TextHighlight) | interface | ×2 | ×3 | A query painted in a conversation: every hit in the tagged texts, the shown one apart. | `src/frontend/features/conversation/useTextHighlights.ts:11-20` |
| [`currentRange`](#interface-currentRange) | function | ×2 | ×2 | The shown hit's range, else null (its text is not rendered the way the store counted it). | `src/frontend/features/conversation/useTextHighlights.ts:56-61` |
| [`scrollToRange`](#interface-scrollToRange) | function | ×2 | ×2 | Scrolls `root` so `range` sits in its middle. Instant: a smooth scroll would race the sentinel that loads an earlier… | `src/frontend/features/conversation/useTextHighlights.ts:104-109` |
| [`useTextHighlights`](#interface-useTextHighlights) | function | ×2 | ×2 | Paints every hit of `highlight` in the texts mounted in `container` and the shown one apart, with the CSS Custom… | `src/frontend/features/conversation/useTextHighlights.ts:67-101` |
| [`TextFinder`](#interface-TextFinder) | type | ×1 | ×1 | Where a query matches in one text: its spans in text order, never overlapping. | `src/frontend/features/conversation/useTextHighlights.ts:6` |
| [`TextMatcher`](#interface-TextMatcher) | type | ×1 | ×1 | Compiles a query into its finder, null for a query without anything to find. A module-level function: an effect keys on… | `src/frontend/features/conversation/useTextHighlights.ts:8` |
| [`elementHits`](#interface-elementHits) | function | ×0 | ×0 | shortcut: markdown the store counts as raw text (link targets, a phrase split by formatting) shifts the later ordinals… | `src/frontend/features/conversation/useTextHighlights.ts:34-48` |
| [`taggedElements`](#interface-taggedElements) | function | ×0 | ×0 | The elements whose `attribute` is `value`, in document order (e.g. an answer's text blocks). | `src/frontend/features/conversation/useTextHighlights.ts:51-53` |

<a id="interface-TextHighlight"></a>

**`TextHighlight`** · `src/frontend/features/conversation/useTextHighlights.ts:11-20` · interface · ×2 files · ×3 uses

```ts
export interface TextHighlight
```

A query painted in a conversation: every hit in the tagged texts, the shown one apart.

<a id="interface-currentRange"></a>

**`currentRange`** · `src/frontend/features/conversation/useTextHighlights.ts:56-61` · function · ×2 files · ×2 uses

```ts
export function currentRange(container: Element, highlight: TextHighlight): Range | null
```

The shown hit's range, else null (its text is not rendered the way the store counted it).

<a id="interface-scrollToRange"></a>

**`scrollToRange`** · `src/frontend/features/conversation/useTextHighlights.ts:104-109` · function · ×2 files · ×2 uses

```ts
export function scrollToRange(root: HTMLElement, range: Range): void
```

Scrolls `root` so `range` sits in its middle. Instant: a smooth scroll would race the sentinel that loads an earlier page.

<a id="interface-useTextHighlights"></a>

**`useTextHighlights`** · `src/frontend/features/conversation/useTextHighlights.ts:67-101` · function · ×2 files · ×2 uses

```ts
export function useTextHighlights(container: RefObject<HTMLElement | null>, highlight: TextHighlight | null): void
```

Paints every hit of `highlight` in the texts mounted in `container` and the shown one apart, with the CSS Custom
Highlight API (the DOM stays untouched), repainted as the texts change. Cleared with the highlight.

<a id="interface-TextFinder"></a>

**`TextFinder`** · `src/frontend/features/conversation/useTextHighlights.ts:6` · type · ×1 files · ×1 uses

```ts
export type TextFinder
```

Where a query matches in one text: its spans in text order, never overlapping.

<a id="interface-TextMatcher"></a>

**`TextMatcher`** · `src/frontend/features/conversation/useTextHighlights.ts:8` · type · ×1 files · ×1 uses

```ts
export type TextMatcher
```

Compiles a query into its finder, null for a query without anything to find. A module-level function: an effect keys on it.

<a id="interface-elementHits"></a>

**`elementHits`** · `src/frontend/features/conversation/useTextHighlights.ts:34-48` · function · ×0 files · ×0 uses

```ts
export function elementHits(element: Element, find: TextFinder): Range[]
```

shortcut: markdown the store counts as raw text (link targets, a phrase split by formatting) shifts the later ordinals of that text, the jump then lands near it.

<a id="interface-taggedElements"></a>

**`taggedElements`** · `src/frontend/features/conversation/useTextHighlights.ts:51-53` · function · ×0 files · ×0 uses

```ts
export function taggedElements(container: Element, attribute: string, value: string): Element[]
```

The elements whose `attribute` is `value`, in document order (e.g. an answer's text blocks).
