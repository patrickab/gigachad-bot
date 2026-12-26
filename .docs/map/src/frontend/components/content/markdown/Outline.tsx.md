# `src/frontend/components/content/markdown/Outline.tsx`

Shows a table of contents beside a long markdown text, with a link to each heading.

Consumes:
- The headings of the rendered markdown, read from the page rather than from the source
- Heading slugs from the anchors helper; the root element's click handler follows the `#slug` links
- A positioned root element, which the outline is placed against

Provides:
- An outline of headings of levels 1 to 4 that follows changes of the rendered text, for one text or for all texts of a chat answer

Invariants:
- Titles and slugs must come from the same anchors helper that resolves the links, or entries lead nowhere

State:
- The heading list, updated by a mutation observer only when it really changed

Facts:
- It carries the prose class itself, because in a chat answer it sits outside any markdown text and would lose the link style
- It stays hidden below three headings
- A single top heading that opens the text counts as the title and is left out
- Only headings that are top-level blocks count, not those inside quotes or folded sections

## Directory

- [`src/frontend/components/content/markdown/`](../markdown.md)

## Imports

- [`src/frontend/components/content/markdown/anchors.ts`](anchors.ts.md)

## Imported by

- [`src/frontend/components/content/markdown/MarkdownRenderer.tsx`](MarkdownRenderer.tsx.md)
- [`src/frontend/features/chat/messages/ChatMessage.tsx`](../../../features/chat/messages/ChatMessage.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Outline`](#interface-Outline) | function | ×2 | ×2 |  | `src/frontend/components/content/markdown/Outline.tsx:30-57` |

<a id="interface-Outline"></a>

**`Outline`** · `src/frontend/components/content/markdown/Outline.tsx:30-57` · function · ×2 files · ×2 uses

```tsx
export function Outline({ root }: { root: RefObject<HTMLDivElement | null> })
```
