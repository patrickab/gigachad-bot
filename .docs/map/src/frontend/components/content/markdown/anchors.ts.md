# `src/frontend/components/content/markdown/anchors.ts`

Markdown anchors: `[Title](#title)` jumps to the heading with that GitHub slug, or to an explicit `<a id="title">`.…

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
