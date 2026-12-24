# `src/frontend/components/content/markdown/formulas.tsx`

Formulas in rendered markdown: KaTeX's own markup, drawn once per formula however often the text around it is parsed…

## Directory

- [`src/frontend/components/content/markdown/`](../markdown.md)

## Imports

- [`src/frontend/components/content/markdown/hast.ts`](hast.ts.md)

## Imported by

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../LaTeXMarkdown.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FORMULA_COMPONENTS`](#interface-FORMULA_COMPONENTS) | constant | ×1 | ×1 |  | `src/frontend/components/content/markdown/formulas.tsx:78` |
| [`rehypeFormulas`](#interface-rehypeFormulas) | function | ×1 | ×1 | Rehype plugin: marks every formula for `FORMULA_COMPONENTS` to draw. | `src/frontend/components/content/markdown/formulas.tsx:41-43` |

<a id="interface-FORMULA_COMPONENTS"></a>

**`FORMULA_COMPONENTS`** · `src/frontend/components/content/markdown/formulas.tsx:78` · constant · ×1 files · ×1 uses

```tsx
export const FORMULA_COMPONENTS: Components
```

<a id="interface-rehypeFormulas"></a>

**`rehypeFormulas`** · `src/frontend/components/content/markdown/formulas.tsx:41-43` · function · ×1 files · ×1 uses

```tsx
export function rehypeFormulas()
```

Rehype plugin: marks every formula for `FORMULA_COMPONENTS` to draw.
