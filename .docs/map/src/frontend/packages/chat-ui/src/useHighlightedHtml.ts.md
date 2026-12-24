# `src/frontend/packages/chat-ui/src/useHighlightedHtml.ts`

React hooks that give components syntax-highlighted code, for finished text and for text still streaming in.

Highlighting is asynchronous, so components show plain code until these hooks return a result.

Consumes:
- The package's one-shot and incremental highlighters

Provides:
- Highlighted HTML, or an empty string until ready
- Highlighted lines for growing code, or null until ready; a streamed block tokenizes each finished line once and its last line again with each change

Invariants:
- Results of superseded code are dropped
- Lines of another language's highlighter are never shown

Facts:
- While new code is being highlighted, both hooks still return the previous code's result
- The one-shot hook keeps its last result after being disabled; the line hook returns null

## Directory

- [`src/frontend/packages/chat-ui/src/`](../src.md)

## Imports

- [`src/frontend/packages/chat-ui/src/syntaxHighlighting.ts`](syntaxHighlighting.ts.md)

## Imported by

- [`src/frontend/features/conversation/tools/DiffView.tsx`](../../../features/conversation/tools/DiffView.tsx.md)
- [`src/frontend/packages/chat-ui/src/CodeBlock.tsx`](CodeBlock.tsx.md)
- [`src/frontend/packages/chat-ui/src/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useHighlightedHtml`](#interface-useHighlightedHtml) | function | ×2 | ×1 | Highlighted HTML of `code`, "" until the async highlight resolves (and while not `enabled`); superseded results are… | `src/frontend/packages/chat-ui/src/useHighlightedHtml.ts:7-22` |
| [`useHighlightedLines`](#interface-useHighlightedLines) | function | ×2 | ×2 | Highlighted lines of `code`, null until the async highlight resolves (and while not `enabled`). For code that grows at… | `src/frontend/packages/chat-ui/src/useHighlightedHtml.ts:28-45` |

<a id="interface-useHighlightedHtml"></a>

**`useHighlightedHtml`** · `src/frontend/packages/chat-ui/src/useHighlightedHtml.ts:7-22` · function · ×2 files · ×1 uses

```ts
export function useHighlightedHtml(code: string, lang: string, enabled = true): string
```

Highlighted HTML of `code`, "" until the async highlight resolves (and while not `enabled`); superseded results are dropped.

<a id="interface-useHighlightedLines"></a>

**`useHighlightedLines`** · `src/frontend/packages/chat-ui/src/useHighlightedHtml.ts:28-45` · function · ×2 files · ×2 uses

```ts
export function useHighlightedLines(code: string, lang: string, enabled = true): HighlightedLines | null
```

Highlighted lines of `code`, null until the async highlight resolves (and while not `enabled`).
For code that grows at its end: a streamed fence tokenizes each line once, not the whole block per character.
