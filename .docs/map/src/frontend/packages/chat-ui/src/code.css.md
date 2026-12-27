# `src/frontend/packages/chat-ui/src/code.css`

Styles of code blocks, mermaid diagrams and mind maps in chat and documents.

Consumes:
- The host's color, radius and font tokens, among them `--divider` and `--danger`, which its header list leaves out
- Shiki's `.line` spans and its `--shiki-dark` variable
- The copy button's `data-outcome` attribute

Provides:
- Line numbers drawn by a CSS counter, so they are never selected or copied
- A copy button that stays visible and red after a failed copy

Invariants:
- No rule here depends on the theme: `--shiki-dark` holds the scheme's variables, which the host redefines for light
- Block margins stay in the `utilities` layer with a single class, so the markdown styles' first- and last-child rules can still zero them

Facts:
- The inline style Shiki puts on its `<pre>` sets only custom properties, so the `!important` box and font rules on that `<pre>` have no inline style to beat
- Token backgrounds are forced transparent because the host's global Shiki rules would repaint them
- The host styles every `pre` as a card; these rules undo that inside a code block

## Directory

- [`src/frontend/packages/chat-ui/src/`](../src.md)

## Imported by

- [`src/frontend/components/content/markdown/MarkdownRenderer.tsx`](../../../components/content/markdown/MarkdownRenderer.tsx.md)
- [`src/frontend/features/chat/toolRenderers.tsx`](../../../features/chat/toolRenderers.tsx.md)
- [`src/frontend/features/conversation/tools/ToolCallRow.tsx`](../../../features/conversation/tools/ToolCallRow.tsx.md)
