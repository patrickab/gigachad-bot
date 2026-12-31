# `src/frontend/features/editor/canvas/diagram/DiagramTools.tsx`

The toolbar's shapes, unfolded on demand, and the switch between hand-drawn and clean diagrams.

## Directory

- [`src/frontend/features/editor/canvas/diagram/`](../diagram.md)

## Imports

- [`src/frontend/components/ui/ToolbarButtons.tsx`](../../../../components/ui/ToolbarButtons.tsx.md)
- [`src/frontend/components/ui/ViewSwitch.tsx`](../../../../components/ui/ViewSwitch.tsx.md)
- [`src/frontend/features/editor/canvas/diagram/useDiagram.ts`](useDiagram.ts.md)
- [`src/frontend/lib/domain/diagramGeometry.ts`](../../../../lib/domain/diagramGeometry.ts.md)
- [`src/frontend/lib/utils.ts`](../../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasToolbar.tsx`](../CanvasToolbar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DiagramLookSwitch`](#interface-DiagramLookSwitch) | function | ×1 | ×1 |  | `src/frontend/features/editor/canvas/diagram/DiagramTools.tsx:46-58` |
| [`DiagramTools`](#interface-DiagramTools) | function | ×1 | ×1 |  | `src/frontend/features/editor/canvas/diagram/DiagramTools.tsx:21-42` |

<a id="interface-DiagramLookSwitch"></a>

**`DiagramLookSwitch`** · `src/frontend/features/editor/canvas/diagram/DiagramTools.tsx:46-58` · function · ×1 files · ×1 uses

```tsx
export function DiagramLookSwitch({ look, onChange }: { look: DiagramLook; onChange: (look: DiagramLook) => void })
```

<a id="interface-DiagramTools"></a>

**`DiagramTools`** · `src/frontend/features/editor/canvas/diagram/DiagramTools.tsx:21-42` · function · ×1 files · ×1 uses

```tsx
export function DiagramTools({ tool, onPick }: { tool: DiagramTool | null; onPick: (tool: DiagramTool | null) => void })
```
