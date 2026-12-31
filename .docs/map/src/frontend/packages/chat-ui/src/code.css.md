# `src/frontend/packages/chat-ui/src/code.css`

Styles of code blocks, mermaid diagrams and mind maps in chat and documents.

Consumes:
- The host's color, radius and font tokens
- Shiki's `.line` spans and its `--shiki-dark` variable
- The copy button's `data-outcome` attribute

Provides:
- Line numbers drawn by a CSS counter, so they are never selected or copied
- A copy button that stays visible and red after a failed copy

Invariants:
- No rule here depends on the theme: `--shiki-dark` holds the scheme's variables, which the host redefines for light
- Block margins stay in the `utilities` layer with a single class, so the markdown styles' first- and last-child rules can still zero them

Facts:
- The card look of `pre` in `app/globals.css` leaves out everything inside `.gc-code`: the block itself is the card, and these rules do not reset radius or shadow
- The box and font of the code's `<pre>` are set here without `!important`

## Directory

- [`src/frontend/packages/chat-ui/src/`](../src.md)

## Imported by

- [`src/frontend/components/content/MarkdownBlock.tsx`](../../../components/content/MarkdownBlock.tsx.md)
- [`src/frontend/components/content/markdown/MarkdownRenderer.tsx`](../../../components/content/markdown/MarkdownRenderer.tsx.md)
- [`src/frontend/features/chat/toolRenderers.tsx`](../../../features/chat/toolRenderers.tsx.md)
- [`src/frontend/features/conversation/tools/ToolCallRow.tsx`](../../../features/conversation/tools/ToolCallRow.tsx.md)
