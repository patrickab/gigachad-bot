# `src/frontend/packages/chat-ui/src/useHighlightedHtml.ts`

React hooks that give components syntax-highlighted code, for finished text and for text still streaming in.

Highlighting is asynchronous, so components show plain code until these hooks return a result.

Consumes:
- The package's one-shot and incremental highlighters

Provides:
- Highlighted HTML, or an empty string until ready or when highlighting fails
- Highlighted lines for growing code, or null until ready; a streamed block tokenizes each finished line once and its last line again with each change

Invariants:
- Results of superseded code are dropped
- Lines of another language's highlighter are never shown

Facts:
- While new code is being highlighted, both hooks still return the previous code's result
- Only the line hook can be disabled, and returns null then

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
| [`useHighlightedHtml`](#interface-useHighlightedHtml) | function | ×2 | ×1 | Highlighted HTML of `code`, "" until the first highlight is ready or when Shiki fails to load. Changed code shows the… | `src/frontend/packages/chat-ui/src/useHighlightedHtml.ts:8-22` |
| [`useHighlightedLines`](#interface-useHighlightedLines) | function | ×2 | ×2 | Like `useHighlightedHtml` for code that grows at its end, such as a streamed fence. Null instead of "", also while not… | `src/frontend/packages/chat-ui/src/useHighlightedHtml.ts:25-41` |

<a id="interface-useHighlightedHtml"></a>

**`useHighlightedHtml`** · `src/frontend/packages/chat-ui/src/useHighlightedHtml.ts:8-22` · function · ×2 files · ×1 uses

```ts
export function useHighlightedHtml(code: string, lang: string): string
```

Highlighted HTML of `code`, "" until the first highlight is ready or when Shiki fails to load. Changed code shows the previous HTML meanwhile.

<a id="interface-useHighlightedLines"></a>

**`useHighlightedLines`** · `src/frontend/packages/chat-ui/src/useHighlightedHtml.ts:25-41` · function · ×2 files · ×2 uses

```ts
export function useHighlightedLines(code: string, lang: string, enabled = true): HighlightedLines | null
```

Like `useHighlightedHtml` for code that grows at its end, such as a streamed fence. Null instead of "", also while not `enabled` and after a change of `lang` until its first highlight.
