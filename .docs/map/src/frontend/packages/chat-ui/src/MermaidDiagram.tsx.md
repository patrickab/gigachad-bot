# `src/frontend/packages/chat-ui/src/MermaidDiagram.tsx`

?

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
| [`MermaidDiagram`](#interface-MermaidDiagram) | function | ×2 | ×1 | A mermaid fence rendered to SVG in the host's color scheme, the source as a code block when it fails. Styled by… | `src/frontend/packages/chat-ui/src/MermaidDiagram.tsx:55-83` |

<a id="interface-MermaidDiagram"></a>

**`MermaidDiagram`** · `src/frontend/packages/chat-ui/src/MermaidDiagram.tsx:55-83` · function · ×2 files · ×1 uses

```tsx
export function MermaidDiagram({ code, theme }: { code: string; theme: ColorScheme })
```

A mermaid fence rendered to SVG in the host's color scheme, the source as a code block when it fails. Styled by `code.css`.
