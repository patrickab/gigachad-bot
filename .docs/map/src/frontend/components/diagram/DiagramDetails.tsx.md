# `src/frontend/components/diagram/DiagramDetails.tsx`

A diagram with the details of what is selected: a side panel right of it in a wide box, a bottom sheet below it in a…

## Directory

- [`src/frontend/components/diagram/`](../diagram.md)

## Imports

- [`src/frontend/components/ui/IconButton.tsx`](../ui/IconButton.tsx.md)
- [`src/frontend/components/ui/SidePanel.tsx`](../ui/SidePanel.tsx.md)
- [`src/frontend/hooks/useElementSize.ts`](../../hooks/useElementSize.ts.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/architecture/ArchitectureDiagramSurface.tsx`](../../features/editor/architecture/ArchitectureDiagramSurface.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/PlanGraph.tsx`](../../features/factory/panel/planGraph/PlanGraph.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DiagramDetails`](#interface-DiagramDetails) | function | ×2 | ×4 | Lays a diagram out with the details of what is selected; fills its parent's box. | `src/frontend/components/diagram/DiagramDetails.tsx:93-136` |

<a id="interface-DiagramDetails"></a>

**`DiagramDetails`** · `src/frontend/components/diagram/DiagramDetails.tsx:93-136` · function · ×2 files · ×4 uses

```tsx
export function DiagramDetails({ children, details, title, actions, onClose, label, focusAfterClose }: DiagramDetailsProps): ReactElement
```

Lays a diagram out with the details of what is selected; fills its parent's box.
