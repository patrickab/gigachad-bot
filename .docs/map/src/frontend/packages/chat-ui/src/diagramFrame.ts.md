# `src/frontend/packages/chat-ui/src/diagramFrame.ts`

Defines the contract between a diagram and the frame a host shows it in, which handles size, pan and zoom.

Provides:
- The props a frame receives: the diagram's markdown fence for copying, the picture's bounds at natural size and the picture

Invariants:
- A frame must not unmount the picture between renders
- Bounds are null while the picture is not drawn yet

## Directory

- [`src/frontend/packages/chat-ui/src/`](../src.md)

## Imported by

- [`src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx`](MarkmapDiagram.tsx.md)
- [`src/frontend/packages/chat-ui/src/MermaidDiagram.tsx`](MermaidDiagram.tsx.md)
- [`src/frontend/packages/chat-ui/src/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DiagramFrame`](#interface-DiagramFrame) | type | ×3 | ×2 |  | `src/frontend/packages/chat-ui/src/diagramFrame.ts:13` |
| [`DiagramFrameProps`](#interface-DiagramFrameProps) | interface | ×3 | ×3 |  | `src/frontend/packages/chat-ui/src/diagramFrame.ts:4-11` |

<a id="interface-DiagramFrame"></a>

**`DiagramFrame`** · `src/frontend/packages/chat-ui/src/diagramFrame.ts:13` · type · ×3 files · ×2 uses

```ts
export type DiagramFrame
```

<a id="interface-DiagramFrameProps"></a>

**`DiagramFrameProps`** · `src/frontend/packages/chat-ui/src/diagramFrame.ts:4-11` · interface · ×3 files · ×3 uses

```ts
export interface DiagramFrameProps
```
