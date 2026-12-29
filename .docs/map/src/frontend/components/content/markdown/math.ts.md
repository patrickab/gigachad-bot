# `src/frontend/components/content/markdown/math.ts`

Decides which dollar signs in markdown are math and which are money or shell variables.

The math parser would pair any two dollars, turning "costs $5 and $10" into a formula. These steps run on the text before it is parsed, and one plugin covers math inside raw HTML, which the math parser never sees.

Consumes:
- Markdown source text, and the raw HTML nodes of the parsed tree

Provides:
- The rule which dollar closes a single-dollar formula, used by the message box's live math too
- A split of a text into plain parts and formulas by that rule, used for raw HTML here and for table cells in markdownTables.ts
- Escaping of single dollars that do not open or close a formula; `$$` is left to the math parser
- `\( \)` and `\[ \]` outside code rewritten to dollar delimiters
- Dollar math inside raw HTML, such as table cells from document OCR, marked as code that KaTeX renders

Invariants:
- Dollar escaping must run before the delimiter rewrite, or the rewritten formulas would be judged again
- Both text steps share one pattern of what code is: inline code, backtick and `~~~` fences, and closed verbatim HTML elements; an open fence reaches to the end of the text
- Only `\(` and `\)` change the text's length, by one character each: another rewrite of another length breaks the offset map, and with it in-place edits

Facts:
- The closing-dollar rule skips a `$` that cannot close and searches on; the split for raw HTML and cells rejects such a formula when it holds an unescaped `$`, so `$5 and $x$` yields only `x` there, while the escaping of plain text keeps the whole span
- Only the dollar step also skips lone HTML tags: in the delimiter rewrite that pattern would swallow `<y\) and \(z>` of `\(x<y\) and \(z>0\)`
- Inline code may break a line but not span a blank line, so a stray backtick shields no later paragraph
- A closing dollar must not be followed by a letter, digit or `_`, stricter than Pandoc, so `"$HOME" "$PATH"` stays text
- In plain text a shell variable followed by a real formula in the same paragraph still pairs with that formula's closing dollar
- Text between two HTML tags is skipped by the escaping, because the raw HTML plugin owns it
- The HTML formulas survive the sanitizer because it keeps `language-*` classes
- The delimiter rewrite changes text offsets; `normalizeMathWithOffsets` maps them back to the written source, which block editing relies on

## Directory

- [`src/frontend/components/content/markdown/`](../markdown.md)

## Imported by

- [`src/frontend/components/content/markdown/MarkdownRenderer.tsx`](MarkdownRenderer.tsx.md)
- [`src/frontend/components/content/markdown/markdownTables.ts`](markdownTables.ts.md)
- [`src/frontend/components/content/markdown/sourceBlocks.ts`](sourceBlocks.ts.md)
- [`src/frontend/components/ui/composerEditor/liveMath.ts`](../../ui/composerEditor/liveMath.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`escapeCurrencyDollars`](#interface-escapeCurrencyDollars) | function | ×1 | ×1 | `input` with every `$` outside code that opens or closes no math as `\$`, so "costs $5 and $10" stays text. | `src/frontend/components/content/markdown/math.ts:97-108` |
| [`mapAroundMath`](#interface-mapAroundMath) | function | ×1 | ×2 | Apply `text` to the parts of `value` outside math and `math` to the formulas, dollars included. | `src/frontend/components/content/markdown/math.ts:69-94` |
| [`normalizeMathDelimiters`](#interface-normalizeMathDelimiters) | constant | ×1 | ×1 | `input` with `\( \)` and `\[ \]` outside code as `$` and `$$`. | `src/frontend/components/content/markdown/math.ts:130` |
| [`normalizeMathWithOffsets`](#interface-normalizeMathWithOffsets) | function | ×1 | ×1 | `input` with `\( \)` and `\[ \]` outside code as `$` and `$$`, and the way back to its offsets. | `src/frontend/components/content/markdown/math.ts:117-127` |
| [`remarkHtmlMath`](#interface-remarkHtmlMath) | function | ×1 | ×1 | Remark plugin: render `$…$` math inside raw HTML, which remark-math never sees (MinerU's `&lt;table>` cells). | `src/frontend/components/content/markdown/math.ts:163-165` |
| [`singleDollarEnd`](#interface-singleDollarEnd) | function | ×1 | ×1 | Index of the closing `$` of the math opened at `open`, or -1 when it is a literal dollar. | `src/frontend/components/content/markdown/math.ts:50-59` |
| [`htmlMathToCode`](#interface-htmlMathToCode) | function | ×0 | ×0 | `html` with its `$`/`$$` math as `language-math` code, which KaTeX renders, outside verbatim tags. | `src/frontend/components/content/markdown/math.ts:137-155` |

<a id="interface-escapeCurrencyDollars"></a>

**`escapeCurrencyDollars`** · `src/frontend/components/content/markdown/math.ts:97-108` · function · ×1 files · ×1 uses

```ts
export function escapeCurrencyDollars(input: string): string
```

`input` with every `$` outside code that opens or closes no math as `\$`, so "costs $5 and $10" stays text.

<a id="interface-mapAroundMath"></a>

**`mapAroundMath`** · `src/frontend/components/content/markdown/math.ts:69-94` · function · ×1 files · ×2 uses

```ts
export function mapAroundMath(
  value: string,
  displayMath: RegExp,
  text: (part: string) => string,
  math: (formula: string, isDisplay: boolean) => string,
): string
```

Apply `text` to the parts of `value` outside math and `math` to the formulas, dollars included.

- A formula is a match of `displayMath`, or `$…$` closed by `singleDollarEnd`
- `$…$` holds no unescaped `$` here, so a price never takes in the formula after it

<a id="interface-normalizeMathDelimiters"></a>

**`normalizeMathDelimiters`** · `src/frontend/components/content/markdown/math.ts:130` · constant · ×1 files · ×1 uses

```ts
export const normalizeMathDelimiters
```

`input` with `\( \)` and `\[ \]` outside code as `$` and `$$`.

<a id="interface-normalizeMathWithOffsets"></a>

**`normalizeMathWithOffsets`** · `src/frontend/components/content/markdown/math.ts:117-127` · function · ×1 files · ×1 uses

```ts
export function normalizeMathWithOffsets(input: string): NormalizedMath
```

`input` with `\( \)` and `\[ \]` outside code as `$` and `$$`, and the way back to its offsets.

<a id="interface-remarkHtmlMath"></a>

**`remarkHtmlMath`** · `src/frontend/components/content/markdown/math.ts:163-165` · function · ×1 files · ×1 uses

```ts
export function remarkHtmlMath()
```

Remark plugin: render `$…$` math inside raw HTML, which remark-math never sees (MinerU's `<table>` cells).

<a id="interface-singleDollarEnd"></a>

**`singleDollarEnd`** · `src/frontend/components/content/markdown/math.ts:50-59` · function · ×1 files · ×1 uses

```ts
export function singleDollarEnd(text: string, open: number): number
```

Index of the closing `$` of the math opened at `open`, or -1 when it is a literal dollar.

Pandoc's rule: no space after the opening and before the closing `$`. Stricter than pandoc, no letter, digit or `_`
follows the closing one, so `"$HOME" "$PATH"` stays text.

<a id="interface-htmlMathToCode"></a>

**`htmlMathToCode`** · `src/frontend/components/content/markdown/math.ts:137-155` · function · ×0 files · ×0 uses

```ts
export function htmlMathToCode(html: string): string
```

`html` with its `$`/`$$` math as `language-math` code, which KaTeX renders, outside verbatim tags.
