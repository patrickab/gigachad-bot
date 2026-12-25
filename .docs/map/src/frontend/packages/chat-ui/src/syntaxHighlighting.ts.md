# `src/frontend/packages/chat-ui/src/syntaxHighlighting.ts`

Colors source code for display, including code that is still streaming in from a model.

Offers a one-shot highlight for finished code and an incremental one for a code block that grows as the model writes. The incremental one keeps long blocks from being highlighted again for every character.

Consumes:
- The Shiki bundle, loaded on first use, and from it the grammar of each language asked for

Provides:
- HTML whose tokens carry one color each, in the `--shiki-dark` variable, which the host's stylesheet must apply; unknown languages come out as plain text
- Incremental results split into settled lines and the last line, equal to the one-shot markup
- Results of one incremental highlighter in the order of its calls

Invariants:
- Settled lines are tokenized once; the grammar state at their end carries over to the next lines
- Code that does not continue the previous call's code starts over
- A grammar state is only used with the grammar object it came from: registering a grammar replaces the ones that embed it (Markdown embeds most), and Shiki refuses the old state with "Not supported!"

State:
- One Shiki instance per page, shared by all callers, with the grammars registered so far
- Settled text, markup, grammar and grammar state per incremental highlighter

Facts:
- Only one theme is passed, for both app schemes: a second one would repeat every token's color in the markup
- The JavaScript regex engine is used to avoid shipping WASM
- A failed load of the bundle or of a grammar is forgotten, so the next call tries again
- A failed bundle load rejects, a failed grammar load gives plain text; after another highlighting error the code is tried as plain text, and only if that fails too the result is an empty string or null
- Fences inside a Markdown or LaTeX block are colored only when their language is already registered
- The `<pre>` attributes and line markup are cut out of Shiki's HTML by string matching, which depends on its output shape

## Directory

- [`src/frontend/packages/chat-ui/src/`](../src.md)

## Imports

- [`src/frontend/packages/chat-ui/src/schemeTheme.ts`](schemeTheme.ts.md)
- [`src/frontend/packages/chat-ui/src/shikiBundle.ts`](shikiBundle.ts.md)

## Imported by

- [`src/frontend/packages/chat-ui/src/useHighlightedHtml.ts`](useHighlightedHtml.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`HighlightedLines`](#interface-HighlightedLines) | interface | ×1 | ×2 | Highlighted code as `CodeBlock` mounts it: Shiki's `&lt;pre>` attributes, the markup of the settled lines and of the last… | `src/frontend/packages/chat-ui/src/syntaxHighlighting.ts:85-92` |
| [`createIncrementalHighlighter`](#interface-createIncrementalHighlighter) | function | ×1 | ×1 | A highlighter for code that grows at its end, a streamed fence: each line is tokenized once, when the line after it… | `src/frontend/packages/chat-ui/src/syntaxHighlighting.ts:119-171` |
| [`highlightCode`](#interface-highlightCode) | function | ×1 | ×1 | HTML in the color scheme's syntax colors. Unknown languages fall back to plain text. Returns "" if highlighting fails. | `src/frontend/packages/chat-ui/src/syntaxHighlighting.ts:69-80` |
| [`IncrementalHighlighter`](#interface-IncrementalHighlighter) | interface | ×0 | ×0 |  | `src/frontend/packages/chat-ui/src/syntaxHighlighting.ts:94-97` |

<a id="interface-HighlightedLines"></a>

**`HighlightedLines`** · `src/frontend/packages/chat-ui/src/syntaxHighlighting.ts:85-92` · interface · ×1 files · ×2 uses

```ts
export interface HighlightedLines
```

Highlighted code as `CodeBlock` mounts it: Shiki's `<pre>` attributes, the markup of the settled lines and of the last line.

<a id="interface-createIncrementalHighlighter"></a>

**`createIncrementalHighlighter`** · `src/frontend/packages/chat-ui/src/syntaxHighlighting.ts:119-171` · function · ×1 files · ×1 uses

```ts
export function createIncrementalHighlighter(lang: string): IncrementalHighlighter
```

A highlighter for code that grows at its end, a streamed fence: each line is tokenized once, when the line after it starts,
and only the last line again per call. The markup equals `highlightCode`'s, split at the last line.

- The grammar's state at the end of the settled lines is kept, the next lines continue from it (TextMate grammars work line by line)
- Code that is no continuation of the last call's starts over, and so does all code once its grammar was replaced
- Unknown languages fall back to plain text, as `highlightCode` does

<a id="interface-highlightCode"></a>

**`highlightCode`** · `src/frontend/packages/chat-ui/src/syntaxHighlighting.ts:69-80` · function · ×1 files · ×1 uses

```ts
export async function highlightCode(code: string, lang: string): Promise<string>
```

HTML in the color scheme's syntax colors. Unknown languages fall back to plain text. Returns "" if highlighting fails.

<a id="interface-IncrementalHighlighter"></a>

**`IncrementalHighlighter`** · `src/frontend/packages/chat-ui/src/syntaxHighlighting.ts:94-97` · interface · ×0 files · ×0 uses

```ts
export interface IncrementalHighlighter
```
