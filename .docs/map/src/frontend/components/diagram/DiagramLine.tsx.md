# `src/frontend/components/diagram/DiagramLine.tsx`

The line of a diagram connection along given points, with its arrow and label, for use inside a React Flow edge type.…

## Directory

- [`src/frontend/components/diagram/`](../diagram.md)

## Imports

- [`src/frontend/components/diagram/DiagramLine.css`](DiagramLine.css.md)
- [`src/frontend/components/diagram/useDiagramDetail.ts`](useDiagramDetail.ts.md)
- [`src/frontend/lib/domain/edgeRouting.ts`](../../lib/domain/edgeRouting.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/architecture/ArchitectureEdge.tsx`](../../features/editor/architecture/ArchitectureEdge.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/PlanGraphSurface.tsx`](../../features/factory/panel/planGraph/PlanGraphSurface.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DiagramLine`](#interface-DiagramLine) | function | ×2 | ×3 |  | `src/frontend/components/diagram/DiagramLine.tsx:58-97` |

<a id="interface-DiagramLine"></a>

**`DiagramLine`** · `src/frontend/components/diagram/DiagramLine.tsx:58-97` · function · ×2 files · ×3 uses

```tsx
export function DiagramLine({ points, shape = "elbow", emphasis = "normal", selected = false, pattern = "solid", isActive = false, color, arrow = true, label, labelAbove, isLabelEdited = false, children }: DiagramLineProps)
```
