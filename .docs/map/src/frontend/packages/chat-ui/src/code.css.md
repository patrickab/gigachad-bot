# `src/frontend/packages/chat-ui/src/code.css`

Styles of code blocks, mermaid diagrams and mind maps in chat and documents.

Consumes:
- The host's color, radius and font tokens, among them `--divider`, which its header list leaves out
- Shiki's `.line` spans and its `--shiki-dark` and `--shiki-light` variables

Provides:
- Line numbers drawn by a CSS counter, so they are never selected or copied

Invariants:
- The block's `data-theme` attribute chooses between `--shiki-dark` and `--shiki-light`, but both hold the same scheme variables, so the colors shown follow the host's theme class
- Block margins stay in the `utilities` layer with a single class, so the markdown styles' first- and last-child rules can still zero them

Facts:
- The inline style Shiki puts on its `<pre>` sets only custom properties, so the `!important` box and font rules on that `<pre>` have no inline style to beat
- Token backgrounds are forced transparent because the host's global Shiki rules would repaint them
- The host styles every `pre` as a card; these rules undo that inside a code block

## Directory

- [`src/frontend/packages/chat-ui/src/`](../src.md)

## Imported by

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/features/chat/toolRenderers.tsx`](../../../features/chat/toolRenderers.tsx.md)
- [`src/frontend/features/conversation/tools/ToolCallRow.tsx`](../../../features/conversation/tools/ToolCallRow.tsx.md)
