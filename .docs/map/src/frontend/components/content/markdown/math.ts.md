# `src/frontend/components/content/markdown/math.ts`

Decides which dollar signs in markdown are math and which are money or shell variables.

The math parser would pair any two dollars, turning "costs $5 and $10" into a formula. These steps run on the text before it is parsed, and one plugin covers math inside raw HTML, which the math parser never sees.

Consumes:
- Markdown source text, and the raw HTML nodes of the parsed tree

Provides:
- The rule which dollar closes a single-dollar formula, used by the message box's live math too
- Escaping of single dollars that do not open or close a formula; `$$` is left to the math parser
- `\( \)` and `\[ \]` outside code rewritten to dollar delimiters
- Dollar math inside raw HTML, such as table cells from document OCR, marked as code that KaTeX renders

Invariants:
- Dollar escaping must run before the delimiter rewrite, or the rewritten formulas would be judged again
- Both text steps share one pattern of what code is: inline code, backtick and `~~~` fences, and closed verbatim HTML elements; an open fence reaches to the end of the text

Facts:
- Only the dollar step also skips lone HTML tags: in the delimiter rewrite that pattern would swallow `<y\) and \(z>` of `\(x<y\) and \(z>0\)`
- Inline code may break a line but not span a blank line, so a stray backtick shields no later paragraph
- A closing dollar must not be followed by a letter, digit or `_`, stricter than Pandoc, so `"$HOME" "$PATH"` stays text
- A shell variable followed by a real formula in the same paragraph still pairs with that formula's closing dollar
- Text between two HTML tags is skipped by the escaping, because the raw HTML plugin owns it
- The HTML formulas survive the sanitizer because it keeps `language-*` classes
- The delimiter rewrite changes text offsets, so block editing is switched off for sources that need it

## Directory

- [`src/frontend/components/content/markdown/`](../markdown.md)

## Imported by

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../LaTeXMarkdown.tsx.md)
- [`src/frontend/components/content/markdown/sourceBlocks.ts`](sourceBlocks.ts.md)
- [`src/frontend/components/ui/composerEditor/liveMath.ts`](../../ui/composerEditor/liveMath.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`normalizeMathDelimiters`](#interface-normalizeMathDelimiters) | function | ×2 | ×2 | Rewrite `\( \)` and `\[ \]` to `$` and `$$` outside code spans and fences. | `src/frontend/components/content/markdown/math.ts:73-86` |
| [`escapeCurrencyDollars`](#interface-escapeCurrencyDollars) | function | ×1 | ×1 | Pandoc's rule for single-dollar math: an opening `$` is followed by a non-space, a closing `$` is preceded by a… | `src/frontend/components/content/markdown/math.ts:58-70` |
| [`remarkHtmlMath`](#interface-remarkHtmlMath) | function | ×1 | ×1 | Remark plugin: render `$…$` math inside raw HTML, which remark-math never sees (MinerU's `&lt;table>` cells). | `src/frontend/components/content/markdown/math.ts:130-132` |
| [`singleDollarEnd`](#interface-singleDollarEnd) | function | ×1 | ×1 | Index of the closing `$` of the math opened at `open`, or -1 when it is a literal dollar. | `src/frontend/components/content/markdown/math.ts:41-50` |
| [`htmlMathToCode`](#interface-htmlMathToCode) | function | ×0 | ×0 | `html` with its `$`/`$$` math as `language-math` code, which KaTeX renders, outside verbatim tags. | `src/frontend/components/content/markdown/math.ts:94-112` |

<a id="interface-normalizeMathDelimiters"></a>

**`normalizeMathDelimiters`** · `src/frontend/components/content/markdown/math.ts:73-86` · function · ×2 files · ×2 uses

```ts
export function normalizeMathDelimiters(input: string): string
```

Rewrite `\( \)` and `\[ \]` to `$` and `$$` outside code spans and fences.

<a id="interface-escapeCurrencyDollars"></a>

**`escapeCurrencyDollars`** · `src/frontend/components/content/markdown/math.ts:58-70` · function · ×1 files · ×1 uses

```ts
export function escapeCurrencyDollars(input: string): string
```

Pandoc's rule for single-dollar math: an opening `$` is followed by a non-space, a closing `$` is
preceded by a non-space and, stricter than pandoc, not followed by a letter, digit or `_`.
Every other `$` becomes `\$`, so "costs $5 and $10" stays text.
Code spans, fences and already escaped `\$` are untouched. Run before `normalizeMathDelimiters`.

<a id="interface-remarkHtmlMath"></a>

**`remarkHtmlMath`** · `src/frontend/components/content/markdown/math.ts:130-132` · function · ×1 files · ×1 uses

```ts
export function remarkHtmlMath()
```

Remark plugin: render `$…$` math inside raw HTML, which remark-math never sees (MinerU's `<table>` cells).

- KaTeX picks the `language-math` code up after the sanitizer, which keeps `language-*` classes

<a id="interface-singleDollarEnd"></a>

**`singleDollarEnd`** · `src/frontend/components/content/markdown/math.ts:41-50` · function · ×1 files · ×1 uses

```ts
export function singleDollarEnd(text: string, open: number): number
```

Index of the closing `$` of the math opened at `open`, or -1 when it is a literal dollar.

<a id="interface-htmlMathToCode"></a>

**`htmlMathToCode`** · `src/frontend/components/content/markdown/math.ts:94-112` · function · ×0 files · ×0 uses

```ts
export function htmlMathToCode(html: string): string
```

`html` with its `$`/`$$` math as `language-math` code, which KaTeX renders, outside verbatim tags.
