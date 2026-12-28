# `src/frontend/features/factory/panel/planGraph/planGraphCrossings.ts`

Cuts plan graph connections at the borders of open cards, as routing joins only cards of one frame, and joins the…

## Directory

- [`src/frontend/features/factory/panel/planGraph/`](../planGraph.md)

## Imports

- [`src/frontend/components/diagram/nestedNodes.ts`](../../../../components/diagram/nestedNodes.ts.md)
- [`src/frontend/components/diagram/useConnectionRoutes.ts`](../../../../components/diagram/useConnectionRoutes.ts.md)
- [`src/frontend/features/factory/panel/planGraph/planGraphLayout.ts`](planGraphLayout.ts.md)
- [`src/frontend/features/factory/panel/planGraph/planGraphModel.ts`](planGraphModel.ts.md)
- [`src/frontend/lib/domain/edgeRouting.ts`](../../../../lib/domain/edgeRouting.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/planGraph/PlanGraphSurface.tsx`](PlanGraphSurface.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`joinPieces`](#interface-joinPieces) | function | ×1 | ×1 | A connection with a piece missing is left out. | `src/frontend/features/factory/panel/planGraph/planGraphCrossings.ts:90-97` |
| [`splitAtBorders`](#interface-splitAtBorders) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/planGraph/planGraphCrossings.ts:28-49` |
| [`RoutablePieces`](#interface-RoutablePieces) | interface | ×0 | ×0 |  | `src/frontend/features/factory/panel/planGraph/planGraphCrossings.ts:9-16` |

<a id="interface-joinPieces"></a>

**`joinPieces`** · `src/frontend/features/factory/panel/planGraph/planGraphCrossings.ts:90-97` · function · ×1 files · ×1 uses

```ts
export function joinPieces(pieceIdsByConnection: RoutablePieces["pieceIdsByConnection"], pieceRoutes: Routes): Routes
```

A connection with a piece missing is left out.

<a id="interface-splitAtBorders"></a>

**`splitAtBorders`** · `src/frontend/features/factory/panel/planGraph/planGraphCrossings.ts:28-49` · function · ×1 files · ×1 uses

```ts
export function splitAtBorders(cards: readonly PlacedCard[], connections: readonly DiagramConnection[]): RoutablePieces
```

<a id="interface-RoutablePieces"></a>

**`RoutablePieces`** · `src/frontend/features/factory/panel/planGraph/planGraphCrossings.ts:9-16` · interface · ×0 files · ×0 uses

```ts
export interface RoutablePieces
```
