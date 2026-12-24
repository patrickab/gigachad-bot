# `src/frontend/packages/chat-ui/src/markdown.css`

Styles of rendered markdown text: headings, lists, tables, links, toggles, the outline and in-place editing.

Applies to everything the markdown renderer outputs, in a full and a compact size. Code blocks and diagrams inside the text have their own stylesheet.

Consumes:
- The host's color, radius and font tokens listed in its header
- The `--md-*` colors of the editor color scheme, with neutral fallbacks
- The wrapper div Streamdown, the markdown renderer, puts around its output

Provides:
- Consistent prose in the full (`.gc-markdown`) and compact (`.gc-markdown-compact`) form
- The look of table editing, block editing, sort headers and the document outline

Invariants:
- Every rule stays under the renderer's root or its own `gc-markdown-*` classes, so other markdown surfaces of the host are untouched
- Block spacing stays in the `utilities` layer, so prose rules and the host's utilities win over it

Facts:
- Block spacing repeats Streamdown's Tailwind classes, which exist only where Tailwind scans Streamdown's files
- Bullets are drawn dots, not list markers, because glyph sizes differ by font
- Checkboxes are drawn by hand because browsers grey out disabled ones, which all read-only checkboxes are
- The tripled class and `:is` selectors only raise specificity; simplifying them changes which padding wins
- The closed outline takes the pointer only on its tick strip, so the text under its titles stays selectable

## Directory

- [`src/frontend/packages/chat-ui/src/`](../src.md)

## Imported by

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../../components/content/LaTeXMarkdown.tsx.md)
