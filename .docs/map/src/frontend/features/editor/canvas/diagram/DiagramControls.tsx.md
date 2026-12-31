# `src/frontend/features/editor/canvas/diagram/DiagramControls.tsx`

What floats over the canvas's diagram: the bar of the selected shape or connection, and the field that edits its text.

## Directory

- [`src/frontend/features/editor/canvas/diagram/`](../diagram.md)

## Imports

- [`src/frontend/components/diagram/DiagramShapes.tsx`](../../../../components/diagram/DiagramShapes.tsx.md)
- [`src/frontend/components/ui/ToolbarButtons.tsx`](../../../../components/ui/ToolbarButtons.tsx.md)
- [`src/frontend/features/editor/canvas/diagram/useDiagram.ts`](useDiagram.ts.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/lib/diagramDrawing.ts`](../../../../lib/diagramDrawing.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](../../../../lib/domain/canvasDocument.ts.md)
- [`src/frontend/lib/domain/diagramGeometry.ts`](../../../../lib/domain/diagramGeometry.ts.md)
- [`src/frontend/lib/domain/edgeRouting.ts`](../../../../lib/domain/edgeRouting.ts.md)
- [`src/frontend/lib/utils.ts`](../../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../CanvasEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DiagramControls`](#interface-DiagramControls) | function | ×1 | ×1 |  | `src/frontend/features/editor/canvas/diagram/DiagramControls.tsx:39-98` |

<a id="interface-DiagramControls"></a>

**`DiagramControls`** · `src/frontend/features/editor/canvas/diagram/DiagramControls.tsx:39-98` · function · ×1 files · ×1 uses

```tsx
export function DiagramControls({ shapes, connections, lines, look, measure, scale, offset, diagram }: DiagramControlsProps)
```
