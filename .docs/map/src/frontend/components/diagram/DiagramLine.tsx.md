# `src/frontend/components/diagram/DiagramLine.tsx`

Draws one diagram connection along given points with arrow and label, for use in a React Flow edge.

Consumes:
- The edge routing path functions, React Flow's store and label layer, and the diagram's detail level

Provides:
- A line with shape, emphasis, dashed, active and colour variants
- A label that scales with the detail level and hides at the smallest

Facts:
- The line can be pressed only in an editable diagram
- Dashed lines are drawn from the head, so that lines sharing their last stretch fill the same places
- It renders again only when the zoom doubles or halves, except while its label is edited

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
