# `src/frontend/packages/chat-ui/src/diagramPrint.ts`

Draws a Mermaid diagram or mind map as SVG for printing, in light colors on white whatever theme is active.

Consumes:
- MermaidDiagram's render queue and MarkmapDiagram's loader, bounds and color roles
- The light theme's role colors on white paper

Provides:
- From a whole markdown fence: the SVG text and its natural size; it rejects when the fence is no diagram or cannot be drawn
- Mind maps drawn with every branch open

Facts:
- A mind map is drawn in an off-screen element on the page because markmap measures its texts, then removed
- It waits 100 ms after setting the data because transitions of no length still end a frame later

## Directory

- [`src/frontend/packages/chat-ui/src/`](../src.md)

## Imports

- [`src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx`](MarkmapDiagram.tsx.md)
- [`src/frontend/packages/chat-ui/src/MermaidDiagram.tsx`](MermaidDiagram.tsx.md)
- [`src/frontend/packages/chat-ui/src/themeColors.ts`](themeColors.ts.md)

## Imported by

- [`src/frontend/packages/chat-ui/src/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`drawDiagramForPrint`](#interface-drawDiagramForPrint) | function | ×2 | ×1 | Draws a whole Markdown fence, a mind map with every branch open. Rejects when it is no diagram or cannot be drawn. | `src/frontend/packages/chat-ui/src/diagramPrint.ts:14-18` |
| [`PrintedDiagram`](#interface-PrintedDiagram) | interface | ×1 | ×0 |  | `src/frontend/packages/chat-ui/src/diagramPrint.ts:6-11` |

<a id="interface-drawDiagramForPrint"></a>

**`drawDiagramForPrint`** · `src/frontend/packages/chat-ui/src/diagramPrint.ts:14-18` · function · ×2 files · ×1 uses

```ts
export async function drawDiagramForPrint(fence: string): Promise<PrintedDiagram>
```

Draws a whole Markdown fence, a mind map with every branch open. Rejects when it is no diagram or cannot be drawn.

<a id="interface-PrintedDiagram"></a>

**`PrintedDiagram`** · `src/frontend/packages/chat-ui/src/diagramPrint.ts:6-11` · interface · ×1 files · ×0 uses

```ts
export interface PrintedDiagram
```
