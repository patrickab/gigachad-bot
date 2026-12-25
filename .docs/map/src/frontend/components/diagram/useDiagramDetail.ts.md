# `src/frontend/components/diagram/useDiagramDetail.ts`

How much a diagram card should show at the current zoom. DiagramSurface keeps the level in a context, so a card…

## Directory

- [`src/frontend/components/diagram/`](../diagram.md)

## Imported by

- [`src/frontend/components/diagram/DiagramLine.tsx`](DiagramLine.tsx.md)
- [`src/frontend/components/diagram/DiagramSurface.tsx`](DiagramSurface.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureEdge.tsx`](../../features/editor/architecture/ArchitectureEdge.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureNodeCard.tsx`](../../features/editor/architecture/ArchitectureNodeCard.tsx.md)
- [`src/frontend/features/factory-panel/planGraph/PlanGraphCard.tsx`](../../features/factory-panel/planGraph/PlanGraphCard.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useDiagramDetail`](#interface-useDiagramDetail) | constant | ×4 | ×4 | The detail level of the surrounding `DiagramSurface`, `full` outside of one. | `src/frontend/components/diagram/useDiagramDetail.ts:24` |
| [`DiagramDetail`](#interface-DiagramDetail) | type | ×3 | ×4 | - `full`: text at its normal size is readable | `src/frontend/components/diagram/useDiagramDetail.ts:10` |
| [`DiagramDetailContext`](#interface-DiagramDetailContext) | constant | ×1 | ×2 |  | `src/frontend/components/diagram/useDiagramDetail.ts:21` |
| [`detailAtZoom`](#interface-detailAtZoom) | function | ×1 | ×1 | `zoom` is React Flow's, which is the one on the screen also inside a canvas: that sizes the diagram's box instead of… | `src/frontend/components/diagram/useDiagramDetail.ts:16-19` |

<a id="interface-useDiagramDetail"></a>

**`useDiagramDetail`** · `src/frontend/components/diagram/useDiagramDetail.ts:24` · constant · ×4 files · ×4 uses

```ts
export const useDiagramDetail
```

The detail level of the surrounding `DiagramSurface`, `full` outside of one.

<a id="interface-DiagramDetail"></a>

**`DiagramDetail`** · `src/frontend/components/diagram/useDiagramDetail.ts:10` · type · ×3 files · ×4 uses

```ts
export type DiagramDetail
```

- `full`: text at its normal size is readable
- `compact`: only a title and one or two marks stay readable
- `minimal`: no text is readable, show a state mark or colour only

<a id="interface-DiagramDetailContext"></a>

**`DiagramDetailContext`** · `src/frontend/components/diagram/useDiagramDetail.ts:21` · constant · ×1 files · ×2 uses

```ts
export const DiagramDetailContext
```

<a id="interface-detailAtZoom"></a>

**`detailAtZoom`** · `src/frontend/components/diagram/useDiagramDetail.ts:16-19` · function · ×1 files · ×1 uses

```ts
export function detailAtZoom(zoom: number): DiagramDetail
```

`zoom` is React Flow's, which is the one on the screen also inside a canvas: that sizes the diagram's box instead of scaling it.
