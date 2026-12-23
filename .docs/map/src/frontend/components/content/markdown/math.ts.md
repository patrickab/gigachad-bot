# `src/frontend/components/content/markdown/math.ts`

Pandoc-style dollar math for the markdown renderer: which `$` open math, `\( \)` delimiters, math inside raw HTML.

## Directory

- [`src/frontend/components/content/markdown/`](../markdown.md)

## Imported by

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../LaTeXMarkdown.tsx.md)
- [`src/frontend/components/content/markdown/sourceBlocks.ts`](sourceBlocks.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`normalizeMathDelimiters`](#interface-normalizeMathDelimiters) | function | ×2 | ×2 | Rewrite `\( \)` and `\[ \]` to `$` and `$$` outside code spans and fences. | `src/frontend/components/content/markdown/math.ts:72-85` |
| [`escapeCurrencyDollars`](#interface-escapeCurrencyDollars) | function | ×1 | ×1 | Pandoc's rule for single-dollar math: an opening `$` is followed by a non-space, a closing `$` is preceded by a… | `src/frontend/components/content/markdown/math.ts:57-69` |
| [`remarkHtmlMath`](#interface-remarkHtmlMath) | function | ×1 | ×1 | Remark plugin: render `$…$` math inside raw HTML, which remark-math never sees (MinerU's `&lt;table>` cells). | `src/frontend/components/content/markdown/math.ts:129-131` |
| [`htmlMathToCode`](#interface-htmlMathToCode) | function | ×0 | ×0 | `html` with its `$`/`$$` math as `language-math` code, which KaTeX renders, outside verbatim tags. | `src/frontend/components/content/markdown/math.ts:93-111` |

<a id="interface-normalizeMathDelimiters"></a>

**`normalizeMathDelimiters`** · `src/frontend/components/content/markdown/math.ts:72-85` · function · ×2 files · ×2 uses

```ts
export function normalizeMathDelimiters(input: string): string
```

Rewrite `\( \)` and `\[ \]` to `$` and `$$` outside code spans and fences.

<a id="interface-escapeCurrencyDollars"></a>

**`escapeCurrencyDollars`** · `src/frontend/components/content/markdown/math.ts:57-69` · function · ×1 files · ×1 uses

```ts
export function escapeCurrencyDollars(input: string): string
```

Pandoc's rule for single-dollar math: an opening `$` is followed by a non-space, a closing `$` is
preceded by a non-space and, stricter than pandoc, not followed by a letter, digit or `_`.
Every other `$` becomes `\$`, so "costs $5 and $10" stays text.
Code spans, fences and already escaped `\$` are untouched. Run before `normalizeMathDelimiters`.

<a id="interface-remarkHtmlMath"></a>

**`remarkHtmlMath`** · `src/frontend/components/content/markdown/math.ts:129-131` · function · ×1 files · ×1 uses

```ts
export function remarkHtmlMath()
```

Remark plugin: render `$…$` math inside raw HTML, which remark-math never sees (MinerU's `<table>` cells).

- KaTeX picks the `language-math` code up after the sanitizer, which keeps `language-*` classes

<a id="interface-htmlMathToCode"></a>

**`htmlMathToCode`** · `src/frontend/components/content/markdown/math.ts:93-111` · function · ×0 files · ×0 uses

```ts
export function htmlMathToCode(html: string): string
```

`html` with its `$`/`$$` math as `language-math` code, which KaTeX renders, outside verbatim tags.
