# `src/frontend/packages/chat-ui/src/useHighlightedHtml.ts`

?

## Directory

- [`src/frontend/packages/chat-ui/src/`](../src.md)

## Imports

- [`src/frontend/packages/chat-ui/src/syntaxHighlighting.ts`](syntaxHighlighting.ts.md)

## Imported by

- [`src/frontend/packages/chat-ui/src/CodeBlock.tsx`](CodeBlock.tsx.md)
- [`src/frontend/packages/chat-ui/src/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useHighlightedHtml`](#interface-useHighlightedHtml) | function | ×2 | ×1 | Highlighted HTML of `code`, "" until the async highlight resolves (and while not `enabled`); superseded results are… | `src/frontend/packages/chat-ui/src/useHighlightedHtml.ts:7-22` |
| [`useHighlightedLines`](#interface-useHighlightedLines) | function | ×1 | ×1 | Highlighted lines of `code`, null until the async highlight resolves (and while not `enabled`). For code that grows at… | `src/frontend/packages/chat-ui/src/useHighlightedHtml.ts:28-45` |

<a id="interface-useHighlightedHtml"></a>

**`useHighlightedHtml`** · `src/frontend/packages/chat-ui/src/useHighlightedHtml.ts:7-22` · function · ×2 files · ×1 uses

```ts
export function useHighlightedHtml(code: string, lang: string, enabled = true): string
```

Highlighted HTML of `code`, "" until the async highlight resolves (and while not `enabled`); superseded results are dropped.

<a id="interface-useHighlightedLines"></a>

**`useHighlightedLines`** · `src/frontend/packages/chat-ui/src/useHighlightedHtml.ts:28-45` · function · ×1 files · ×1 uses

```ts
export function useHighlightedLines(code: string, lang: string, enabled = true): HighlightedLines | null
```

Highlighted lines of `code`, null until the async highlight resolves (and while not `enabled`).
For code that grows at its end: a streamed fence tokenizes each line once, not the whole block per character.
