# `src/frontend/components/diagram/DiagramCard.tsx`

The frame of one card in a diagram drawn with React Flow: border, fill and state, the same for every diagram; what it…

## Directory

- [`src/frontend/components/diagram/`](../diagram.md)

## Imports

- [`src/frontend/components/diagram/DiagramCard.css`](DiagramCard.css.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/architecture/ArchitectureNodeCard.tsx`](../../features/editor/architecture/ArchitectureNodeCard.tsx.md)
- [`src/frontend/features/pi/planGraph/PlanGraphCard.tsx`](../../features/pi/planGraph/PlanGraphCard.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DiagramCard`](#interface-DiagramCard) | function | ×2 | ×4 |  | `src/frontend/components/diagram/DiagramCard.tsx:22-39` |

<a id="interface-DiagramCard"></a>

**`DiagramCard`** · `src/frontend/components/diagram/DiagramCard.tsx:22-39` · function · ×2 files · ×4 uses

```tsx
export function DiagramCard({ kind, header, selected = false, emphasis = "normal", className, children, ...domProps }: DiagramCardProps)
```
