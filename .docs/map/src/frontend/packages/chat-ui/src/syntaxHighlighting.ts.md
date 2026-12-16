# `src/frontend/packages/chat-ui/src/syntaxHighlighting.ts`

?

## Directory

- [`src/frontend/packages/chat-ui/src/`](../src.md)

## Imports

- [`src/frontend/packages/chat-ui/src/shikiBundle.ts`](shikiBundle.ts.md)

## Imported by

- [`src/frontend/packages/chat-ui/src/useHighlightedHtml.ts`](useHighlightedHtml.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`HighlightedLines`](#interface-HighlightedLines) | interface | ×1 | ×2 | Highlighted code as `CodeBlock` mounts it: Shiki's `&lt;pre>` attributes, the markup of the settled lines and of the last… | `src/frontend/packages/chat-ui/src/syntaxHighlighting.ts:52-59` |
| [`createIncrementalHighlighter`](#interface-createIncrementalHighlighter) | function | ×1 | ×1 | A highlighter for code that grows at its end, a streamed fence: each line is tokenized once, when the line after it… | `src/frontend/packages/chat-ui/src/syntaxHighlighting.ts:86-133` |
| [`highlightCode`](#interface-highlightCode) | function | ×1 | ×1 | Dual-theme HTML (CSS vars per scheme). Unknown languages fall back to plain text. Returns "" if highlighting fails. | `src/frontend/packages/chat-ui/src/syntaxHighlighting.ts:36-49` |
| [`IncrementalHighlighter`](#interface-IncrementalHighlighter) | interface | ×0 | ×0 |  | `src/frontend/packages/chat-ui/src/syntaxHighlighting.ts:61-64` |

<a id="interface-HighlightedLines"></a>

**`HighlightedLines`** · `src/frontend/packages/chat-ui/src/syntaxHighlighting.ts:52-59` · interface · ×1 files · ×2 uses

```ts
export interface HighlightedLines
```

Highlighted code as `CodeBlock` mounts it: Shiki's `<pre>` attributes, the markup of the settled lines and of the last line.

<a id="interface-createIncrementalHighlighter"></a>

**`createIncrementalHighlighter`** · `src/frontend/packages/chat-ui/src/syntaxHighlighting.ts:86-133` · function · ×1 files · ×1 uses

```ts
export function createIncrementalHighlighter(lang: string): IncrementalHighlighter
```

A highlighter for code that grows at its end, a streamed fence: each line is tokenized once, when the line after it starts,
and only the last line again per call. The markup equals `highlightCode`'s, split at the last line.

- The grammar's state at the end of the settled lines is kept, the next lines continue from it (TextMate grammars work line by line)
- Code that is no continuation of the last call's starts over
- Unknown languages fall back to plain text, as `highlightCode` does

<a id="interface-highlightCode"></a>

**`highlightCode`** · `src/frontend/packages/chat-ui/src/syntaxHighlighting.ts:36-49` · function · ×1 files · ×1 uses

```ts
export async function highlightCode(code: string, lang: string): Promise<string>
```

Dual-theme HTML (CSS vars per scheme). Unknown languages fall back to plain text. Returns "" if highlighting fails.

<a id="interface-IncrementalHighlighter"></a>

**`IncrementalHighlighter`** · `src/frontend/packages/chat-ui/src/syntaxHighlighting.ts:61-64` · interface · ×0 files · ×0 uses

```ts
export interface IncrementalHighlighter
```
