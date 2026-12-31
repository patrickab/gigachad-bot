# `src/frontend/components/diagram/DiagramCard.tsx`

The box of one card in a diagram: border, fill, header for frames, selection and highlighting.

Provides:
- A card or a frame holding other cards, filling its React Flow node

Facts:
- Whoever colours the border sets `--diagram-card-ink` to the same colour; `--diagram-card-weight` is the border width
- A heavier border is drawn as an outer shadow so that content does not move

## Directory

- [`src/frontend/components/diagram/`](../diagram.md)

## Imports

- [`src/frontend/components/diagram/DiagramCard.css`](DiagramCard.css.md)
- [`src/frontend/hooks/useElementSize.ts`](../../hooks/useElementSize.ts.md)
- [`src/frontend/lib/diagramDrawing.ts`](../../lib/diagramDrawing.ts.md)
- [`src/frontend/lib/settings/deviceSettings.ts`](../../lib/settings/deviceSettings.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/architecture/ArchitectureNodeCard.tsx`](../../features/editor/architecture/ArchitectureNodeCard.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/PlanGraphCard.tsx`](../../features/factory/panel/planGraph/PlanGraphCard.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DiagramCard`](#interface-DiagramCard) | function | ×2 | ×4 |  | `src/frontend/components/diagram/DiagramCard.tsx:36-55` |

<a id="interface-DiagramCard"></a>

**`DiagramCard`** · `src/frontend/components/diagram/DiagramCard.tsx:36-55` · function · ×2 files · ×4 uses

```tsx
export function DiagramCard({ kind, header, selected = false, emphasis = "normal", className, children, ...domProps }: DiagramCardProps)
```
