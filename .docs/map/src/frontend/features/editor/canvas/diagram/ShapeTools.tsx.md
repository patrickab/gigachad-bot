# `src/frontend/features/editor/canvas/diagram/ShapeTools.tsx`

The toolbar's shapes, unfolded on demand.

## Directory

- [`src/frontend/features/editor/canvas/diagram/`](../diagram.md)

## Imports

- [`src/frontend/components/ui/ToolbarButtons.tsx`](../../../../components/ui/ToolbarButtons.tsx.md)
- [`src/frontend/components/ui/UnfoldingTools.tsx`](../../../../components/ui/UnfoldingTools.tsx.md)
- [`src/frontend/features/editor/canvas/diagram/useDiagram.ts`](useDiagram.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasToolbar.tsx`](../CanvasToolbar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ShapeTools`](#interface-ShapeTools) | function | ×1 | ×1 | Folding the shapes in puts the chosen one away. | `src/frontend/features/editor/canvas/diagram/ShapeTools.tsx:20-34` |

<a id="interface-ShapeTools"></a>

**`ShapeTools`** · `src/frontend/features/editor/canvas/diagram/ShapeTools.tsx:20-34` · function · ×1 files · ×1 uses

```tsx
export function ShapeTools({ tool, onPick }: { tool: string | null; onPick: (tool: DiagramTool | null) => void })
```

Folding the shapes in puts the chosen one away.
