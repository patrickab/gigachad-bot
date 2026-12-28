# `src/frontend/packages/chat-ui/src/diagramPrint.ts`

Draws a mermaid or markmap fence for paper: as SVG text in the light theme's colors on white, whatever theme is active.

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
