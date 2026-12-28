# `src/frontend/components/diagram/DiagramCard.tsx`

The border, fill and state of one card in a diagram; it fills its React Flow node and does not clip its content. Who…

## Directory

- [`src/frontend/components/diagram/`](../diagram.md)

## Imports

- [`src/frontend/components/diagram/DiagramCard.css`](DiagramCard.css.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/architecture/ArchitectureNodeCard.tsx`](../../features/editor/architecture/ArchitectureNodeCard.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/PlanGraphCard.tsx`](../../features/factory/panel/planGraph/PlanGraphCard.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DiagramCard`](#interface-DiagramCard) | function | ×2 | ×4 |  | `src/frontend/components/diagram/DiagramCard.tsx:19-36` |

<a id="interface-DiagramCard"></a>

**`DiagramCard`** · `src/frontend/components/diagram/DiagramCard.tsx:19-36` · function · ×2 files · ×4 uses

```tsx
export function DiagramCard({ kind, header, selected = false, emphasis = "normal", className, children, ...domProps }: DiagramCardProps)
```
