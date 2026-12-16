# `src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx`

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
| [`MarkmapDiagram`](#interface-MarkmapDiagram) | function | ×2 | ×1 | A markmap fence as a pannable, zoomable mind map in the host's color scheme, the source as a code block when it fails.… | `src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx:46-165` |
| [`MarkmapViewport`](#interface-MarkmapViewport) | interface | ×2 | ×1 | The map's viewport, for a host that moves its camera (e.g. keeps it centered while an embedding canvas zooms). The map… | `src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx:36-43` |

<a id="interface-MarkmapDiagram"></a>

**`MarkmapDiagram`** · `src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx:46-165` · function · ×2 files · ×1 uses

```tsx
export function MarkmapDiagram({ code, theme, viewportRef }: { code: string; theme: ColorScheme; viewportRef?: Ref<MarkmapViewport> })
```

A markmap fence as a pannable, zoomable mind map in the host's color scheme, the source as a code block when it fails. Styled by `code.css`.

<a id="interface-MarkmapViewport"></a>

**`MarkmapViewport`** · `src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx:36-43` · interface · ×2 files · ×1 uses

```tsx
export interface MarkmapViewport
```

The map's viewport, for a host that moves its camera (e.g. keeps it centered while an embedding canvas zooms).
The map is a viewport pinned to its top-left corner, like React Flow.
