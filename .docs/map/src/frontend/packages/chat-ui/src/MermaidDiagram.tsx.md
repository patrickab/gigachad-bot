# `src/frontend/packages/chat-ui/src/MermaidDiagram.tsx`

Draws a mermaid code fence as a diagram in the app's colors.

A streamed fence grows every frame, so its source shows as a code block until it rests for a moment and is drawn then. The wait is decided here for mind maps too.

Consumes:
- The mermaid library and its math plugin, both loaded only when the first diagram appears because they are large
- The role colours of the active theme on the root element, as RGB or RGBA
- The page's `--font-sans`, resolved to the font family it stands for

Provides:
- The original fence in `data-markdown-source`, so copying a selection yields the source
- The source as a code block while it grows and when mermaid rejects it
- The wait before a diagram is drawn: none for the source it mounted with, 150 ms of rest for a changed one

Invariants:
- Mermaid renders run one at a time across the page
- Each render gets a fresh id
- Mermaid's strict security level stays on, because its svg goes into the page as raw HTML
- A queued render that was superseded before it began is skipped
- The `theme` prop must match the page's theme: it sets mermaid's `darkMode` and triggers the redraw, the colours come from the page

State:
- A module-level promise queue that serializes all renders

Facts:
- Mermaid measures labels on a canvas, which ignores a CSS variable as font: it must get the resolved family
- Mermaid cannot parse OKLCH, so role colours are converted first
- An unresolved role colour is left out of the theme variables, not passed as undefined, so mermaid keeps its default
- Formulas in labels need the separate math plugin, registered again before every render
- Mermaid is initialized again before every render, so a theme switch never inherits old colors
- On a theme switch the diagram in the old colors stays until the new one is drawn
- The first prefix of a streamed fence counts as the mounted source, so it is drawn or rejected at once

## Directory

- [`src/frontend/packages/chat-ui/src/`](../src.md)

## Imports

- [`src/frontend/packages/chat-ui/src/CodeBlock.tsx`](CodeBlock.tsx.md)
- [`src/frontend/packages/chat-ui/src/diagramFrame.ts`](diagramFrame.ts.md)
- [`src/frontend/packages/chat-ui/src/fenceCode.ts`](fenceCode.ts.md)
- [`src/frontend/packages/chat-ui/src/themeColors.ts`](themeColors.ts.md)

## Imported by

- [`src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx`](MarkmapDiagram.tsx.md)
- [`src/frontend/packages/chat-ui/src/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MermaidDiagram`](#interface-MermaidDiagram) | function | ×2 | ×1 | A mermaid fence rendered to SVG in the host's color scheme, the source as a code block while it grows or when it fails.… | `src/frontend/packages/chat-ui/src/MermaidDiagram.tsx:99-135` |
| [`useDrawDelayMs`](#interface-useDrawDelayMs) | function | ×1 | ×1 | How long `code` must rest before it is drawn: not at all for the code the component mounted with. | `src/frontend/packages/chat-ui/src/MermaidDiagram.tsx:21-24` |

<a id="interface-MermaidDiagram"></a>

**`MermaidDiagram`** · `src/frontend/packages/chat-ui/src/MermaidDiagram.tsx:99-135` · function · ×2 files · ×1 uses

```tsx
export function MermaidDiagram({ code, theme, Frame }: { code: string; theme: ColorScheme; Frame: DiagramFrame })
```

A mermaid fence rendered to SVG in the host's color scheme, the source as a code block while it grows or when it fails. Styled by `code.css`.

<a id="interface-useDrawDelayMs"></a>

**`useDrawDelayMs`** · `src/frontend/packages/chat-ui/src/MermaidDiagram.tsx:21-24` · function · ×1 files · ×1 uses

```tsx
export function useDrawDelayMs(code: string): number
```

How long `code` must rest before it is drawn: not at all for the code the component mounted with.
