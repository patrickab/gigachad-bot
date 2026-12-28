# `src/frontend/components/content/markdown/formulas.tsx`

Draws math formulas in rendered markdown with KaTeX and reuses each drawing when the text is parsed again.

A streamed text is parsed again and again, and drawing its formulas each time would be wasted work. One step marks each formula in the parsed tree with an element holding its TeX; a component draws it, taking finished drawings from a cache.

Consumes:
- Code elements of class `language-math` in the parsed tree: inside `<pre>` a display formula, alone an inline one
- KaTeX, loaded with the first formula (`katex.ts`); its markup's root must be one `<span>` carrying only a class

Provides:
- A tree step and the component that draws what it marks; both must be registered for formulas to show
- The formula's source while KaTeX is not loaded yet

Invariants:
- The step must run after the sanitizer, which drops a `gc-formula` element written as raw HTML: only KaTeX's output is set as HTML
- A drawn formula has no wrapper around KaTeX's root, because display formulas count as blocks of the text

State:
- A module-wide cache of the 500 most recently used drawings, keyed by display mode and TeX

Facts:
- Each formula also memoizes its own drawing, so a text with more formulas than the cache holds does not redraw all of them on every parse
- A rejected formula is drawn a second time with throwing enabled, only to learn KaTeX's reason
- Table sorting orders formula cells by the TeX text inside the `gc-formula` element

## Directory

- [`src/frontend/components/content/markdown/`](../markdown.md)

## Imports

- [`src/frontend/components/content/markdown/hast.ts`](hast.ts.md)
- [`src/frontend/components/content/markdown/katex.ts`](katex.ts.md)

## Imported by

- [`src/frontend/components/content/markdown/MarkdownRenderer.tsx`](MarkdownRenderer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FORMULA_COMPONENTS`](#interface-FORMULA_COMPONENTS) | constant | ×1 | ×1 |  | `src/frontend/components/content/markdown/formulas.tsx:81` |
| [`rehypeFormulas`](#interface-rehypeFormulas) | function | ×1 | ×1 | Rehype plugin: marks every formula for `FORMULA_COMPONENTS` to draw. Must run after the sanitizer, which drops a… | `src/frontend/components/content/markdown/formulas.tsx:43-45` |

<a id="interface-FORMULA_COMPONENTS"></a>

**`FORMULA_COMPONENTS`** · `src/frontend/components/content/markdown/formulas.tsx:81` · constant · ×1 files · ×1 uses

```tsx
export const FORMULA_COMPONENTS: Components
```

<a id="interface-rehypeFormulas"></a>

**`rehypeFormulas`** · `src/frontend/components/content/markdown/formulas.tsx:43-45` · function · ×1 files · ×1 uses

```tsx
export function rehypeFormulas()
```

Rehype plugin: marks every formula for `FORMULA_COMPONENTS` to draw.
Must run after the sanitizer, which drops a `gc-formula` written as raw HTML.
