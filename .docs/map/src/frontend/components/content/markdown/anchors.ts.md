# `src/frontend/components/content/markdown/anchors.ts`

Resolves `#heading` links inside a markdown text to the heading they name and scrolls to it.

One page can show many markdown texts with equal headings, so links are resolved within their own text instead of through page-wide ids.

Consumes:
- The rendered headings and explicit ids or names in one markdown root

Provides:
- GitHub-style slugs for all headings, repeated ones numbered
- The target element of a `#slug` link, or null
- Scrolling to an element that opens the folded sections around it and respects reduced motion

Invariants:
- Explicit ids and names win over heading slugs
- Ids are also matched with the `user-content-` prefix, which the sanitizer puts before ids written in the markdown

Facts:
- A heading's formula appears twice in the page (KaTeX and MathML), so the title takes only the visible copy
- A heading without any slug characters is called `section`

## Directory

- [`src/frontend/components/content/markdown/`](../markdown.md)

## Imported by

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../LaTeXMarkdown.tsx.md)
- [`src/frontend/components/content/markdown/Outline.tsx`](Outline.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`anchorTarget`](#interface-anchorTarget) | function | ×1 | ×1 | What `href` (`#slug`) names inside `root`. | `src/frontend/components/content/markdown/anchors.ts:32-40` |
| [`headingSlugs`](#interface-headingSlugs) | function | ×1 | ×1 | Every heading of `root` with its slug. Repeated ones count up as on GitHub: `title`, `title-1`. | `src/frontend/components/content/markdown/anchors.ts:21-29` |
| [`headingTitle`](#interface-headingTitle) | constant | ×1 | ×1 | The heading's text as shown: KaTeX holds each formula twice, its MathML copy is left out. | `src/frontend/components/content/markdown/anchors.ts:7-8` |
| [`jumpTo`](#interface-jumpTo) | function | ×1 | ×1 | Smooth unless the user prefers reduced motion. Opens the toggles the element is folded in. | `src/frontend/components/content/markdown/anchors.ts:14-18` |

<a id="interface-anchorTarget"></a>

**`anchorTarget`** · `src/frontend/components/content/markdown/anchors.ts:32-40` · function · ×1 files · ×1 uses

```ts
export function anchorTarget(root: Element, href: string): Element | null
```

What `href` (`#slug`) names inside `root`.

<a id="interface-headingSlugs"></a>

**`headingSlugs`** · `src/frontend/components/content/markdown/anchors.ts:21-29` · function · ×1 files · ×1 uses

```ts
export function headingSlugs(root: Element): Map<Element, string>
```

Every heading of `root` with its slug. Repeated ones count up as on GitHub: `title`, `title-1`.

<a id="interface-headingTitle"></a>

**`headingTitle`** · `src/frontend/components/content/markdown/anchors.ts:7-8` · constant · ×1 files · ×1 uses

```ts
export const headingTitle
```

The heading's text as shown: KaTeX holds each formula twice, its MathML copy is left out.

<a id="interface-jumpTo"></a>

**`jumpTo`** · `src/frontend/components/content/markdown/anchors.ts:14-18` · function · ×1 files · ×1 uses

```ts
export function jumpTo(element: Element)
```

Smooth unless the user prefers reduced motion. Opens the toggles the element is folded in.
