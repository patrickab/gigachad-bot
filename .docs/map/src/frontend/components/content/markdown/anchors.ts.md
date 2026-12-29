# `src/frontend/components/content/markdown/anchors.ts`

Resolves `#heading` links inside a markdown text to the heading they name and scrolls to it.

One page can show many markdown texts with equal headings, so links are resolved within a root element instead of through page-wide ids. The root is one text, or an element that holds the several texts of one chat answer.

Consumes:
- The rendered headings and explicit ids or names of the texts in the root

Provides:
- GitHub-style slugs for all headings, repeated ones numbered across the root's texts
- A click handler that follows a `#slug` link: it scrolls there, opens the folded sections around the target and respects reduced motion

Invariants:
- Explicit ids and names win over heading slugs
- Ids are also matched with the `user-content-` prefix, which the sanitizer puts before ids written in the markdown
- Of a root that is no text itself, only texts that are its direct children count: reasoning lies deeper and stays out

Facts:
- The click handler ignores a click already handled, so a root around a text only gets the links the text could not resolve
- A heading's formula appears twice in the page (KaTeX and MathML), so the title takes only the visible copy
- A heading without any slug characters is called `section`

## Directory

- [`src/frontend/components/content/markdown/`](../markdown.md)

## Imports

- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/components/content/markdown/MarkdownRenderer.tsx`](MarkdownRenderer.tsx.md)
- [`src/frontend/components/content/markdown/Outline.tsx`](Outline.tsx.md)
- [`src/frontend/features/chat/messages/ChatMessage.tsx`](../../../features/chat/messages/ChatMessage.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`followAnchorLink`](#interface-followAnchorLink) | function | ×2 | ×2 | Click handler of a root: jumps to what the clicked link names inside it, false when it names nothing there. | `src/frontend/components/content/markdown/anchors.ts:53-61` |
| [`headingSlugs`](#interface-headingSlugs) | function | ×1 | ×1 | Every heading of `root` with its slug. Repeated ones count up as on GitHub: `title`, `title-1`. | `src/frontend/components/content/markdown/anchors.ts:31-39` |
| [`headingTitle`](#interface-headingTitle) | constant | ×1 | ×1 | The heading's text as shown: KaTeX holds each formula twice, its MathML copy is left out. | `src/frontend/components/content/markdown/anchors.ts:10-11` |
| [`textsOf`](#interface-textsOf) | constant | ×1 | ×1 | The markdown texts `root` stands for: itself, or those directly inside it, not those deeper down such as reasoning. | `src/frontend/components/content/markdown/anchors.ts:16-17` |

<a id="interface-followAnchorLink"></a>

**`followAnchorLink`** · `src/frontend/components/content/markdown/anchors.ts:53-61` · function · ×2 files · ×2 uses

```ts
export function followAnchorLink(event: MouseEvent<Element>): boolean
```

Click handler of a root: jumps to what the clicked link names inside it, false when it names nothing there.

<a id="interface-headingSlugs"></a>

**`headingSlugs`** · `src/frontend/components/content/markdown/anchors.ts:31-39` · function · ×1 files · ×1 uses

```ts
export function headingSlugs(root: Element): Map<Element, string>
```

Every heading of `root` with its slug. Repeated ones count up as on GitHub: `title`, `title-1`.

<a id="interface-headingTitle"></a>

**`headingTitle`** · `src/frontend/components/content/markdown/anchors.ts:10-11` · constant · ×1 files · ×1 uses

```ts
export const headingTitle
```

The heading's text as shown: KaTeX holds each formula twice, its MathML copy is left out.

<a id="interface-textsOf"></a>

**`textsOf`** · `src/frontend/components/content/markdown/anchors.ts:16-17` · constant · ×1 files · ×1 uses

```ts
export const textsOf
```

The markdown texts `root` stands for: itself, or those directly inside it, not those deeper down such as reasoning.
