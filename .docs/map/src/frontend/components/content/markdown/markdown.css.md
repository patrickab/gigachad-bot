# `src/frontend/components/content/markdown/markdown.css`

Styles the text of the app's rendered markdown: headings, lists, tables, checkboxes, editing controls and outline.

Consumes:
- The color, radius and font variables of the app's global stylesheet
- The `data-markdown-padded` attribute the renderer sets on a root given the `padding` prop

Provides:
- Prose styles scoped to the renderer's root classes, the normal one and the compact one

Facts:
- Never select on the `style` attribute with a subject as broad as `:last-child`: every inline style write on an ancestor, such as each pointer move of a canvas pan, then restyles its whole subtree
- The outline opens by setting variables on its list: with a selector from `:has()` down to `span`, each element added to a text restyles all spans of its formulas and code
- Headings, quotes, rules and images share their base rules between normal and compact text; the compact block holds only what differs
- The compact rules win by their order alone, so they must stay after the shared ones
- The task checkbox tick is an inline copy of the lucide check used by tool call rows

## Directory

- [`src/frontend/components/content/markdown/`](../markdown.md)

## Imported by

- [`src/frontend/components/content/markdown/MarkdownRenderer.tsx`](MarkdownRenderer.tsx.md)
