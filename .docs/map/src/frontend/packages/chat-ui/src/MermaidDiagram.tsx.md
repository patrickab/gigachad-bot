# `src/frontend/packages/chat-ui/src/MermaidDiagram.tsx`

Draws a mermaid code fence as a diagram in the app's colors.

Consumes:
- The mermaid library and its math plugin, both loaded only when the first diagram appears because they are large
- The fixed RGB diagram colors
- The page's `--font-sans`, resolved to the font family it stands for

Provides:
- The original fence in `data-markdown-source`, so copying a selection yields the source
- The source as a code block when mermaid rejects it

Invariants:
- Mermaid renders run one at a time across the page: it is a singleton that corrupts on concurrent calls
- Each render gets a fresh id: reusing one collides with the svg still in the page and fails
- Mermaid's strict security level stays on, because its svg goes into the page as raw HTML

State:
- A module-level promise queue that serializes all renders

Facts:
- Mermaid measures labels on a canvas, which ignores a CSS variable as font: it must get the resolved family
- Formulas in labels need the separate math plugin, registered again before every render
- Mermaid is initialized again before every render, so a theme switch never inherits old colors
- Only mermaid's "base" theme respects custom colors; named themes ignore them
- A result for earlier code or another theme counts as pending, so every change shows the placeholder first
- A queued render runs even when newer code replaced it, only its result is dropped: while a fence streams, every change is parsed, and the view alternates between placeholder and code block

## Directory

- [`src/frontend/packages/chat-ui/src/`](../src.md)

## Imports

- [`src/frontend/packages/chat-ui/src/CodeBlock.tsx`](CodeBlock.tsx.md)
- [`src/frontend/packages/chat-ui/src/diagramPalette.ts`](diagramPalette.ts.md)
- [`src/frontend/packages/chat-ui/src/selectionToMarkdown.ts`](selectionToMarkdown.ts.md)

## Imported by

- [`src/frontend/packages/chat-ui/src/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MermaidDiagram`](#interface-MermaidDiagram) | function | ×2 | ×1 | A mermaid fence rendered to SVG in the host's color scheme, the source as a code block when it fails. Styled by… | `src/frontend/packages/chat-ui/src/MermaidDiagram.tsx:58-86` |

<a id="interface-MermaidDiagram"></a>

**`MermaidDiagram`** · `src/frontend/packages/chat-ui/src/MermaidDiagram.tsx:58-86` · function · ×2 files · ×1 uses

```tsx
export function MermaidDiagram({ code, theme }: { code: string; theme: ColorScheme })
```

A mermaid fence rendered to SVG in the host's color scheme, the source as a code block when it fails. Styled by `code.css`.
