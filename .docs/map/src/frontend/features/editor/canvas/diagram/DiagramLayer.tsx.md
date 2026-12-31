# `src/frontend/features/editor/canvas/diagram/DiagramLayer.tsx`

The canvas's shapes and connections, pressed to select, move, resize and connect them.

## Directory

- [`src/frontend/features/editor/canvas/diagram/`](../diagram.md)

## Imports

- [`src/frontend/components/diagram/DiagramShapes.tsx`](../../../../components/diagram/DiagramShapes.tsx.md)
- [`src/frontend/features/editor/canvas/diagram/useDiagram.ts`](useDiagram.ts.md)
- [`src/frontend/lib/diagramDrawing.ts`](../../../../lib/diagramDrawing.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](../../../../lib/domain/canvasDocument.ts.md)
- [`src/frontend/lib/domain/diagramGeometry.ts`](../../../../lib/domain/diagramGeometry.ts.md)
- [`src/frontend/lib/domain/edgeRouting.ts`](../../../../lib/domain/edgeRouting.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../CanvasEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DiagramLayer`](#interface-DiagramLayer) | function | ×1 | ×1 |  | `src/frontend/features/editor/canvas/diagram/DiagramLayer.tsx:32-82` |

<a id="interface-DiagramLayer"></a>

**`DiagramLayer`** · `src/frontend/features/editor/canvas/diagram/DiagramLayer.tsx:32-82` · function · ×1 files · ×1 uses

```tsx
export function DiagramLayer({ shapes, connections, lines, look, measure, scale, diagram, isInteractive, spaceDown }: DiagramLayerProps)
```
