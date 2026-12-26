# `src/frontend/features/factory/panel/planGraph/planGraphCrossings.ts`

Leads the plan graph's connections through the borders of open cards: a wave can wait for a wave of another plan, while…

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
| [`joinPieces`](#interface-joinPieces) | function | ×1 | ×1 | The routes of the whole connections from those of their pieces; a connection with a piece missing is left out. | `src/frontend/features/factory/panel/planGraph/planGraphCrossings.ts:97-104` |
| [`splitAtBorders`](#interface-splitAtBorders) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/planGraph/planGraphCrossings.ts:35-56` |
| [`RoutablePieces`](#interface-RoutablePieces) | interface | ×0 | ×0 |  | `src/frontend/features/factory/panel/planGraph/planGraphCrossings.ts:15-22` |

<a id="interface-joinPieces"></a>

**`joinPieces`** · `src/frontend/features/factory/panel/planGraph/planGraphCrossings.ts:97-104` · function · ×1 files · ×1 uses

```ts
export function joinPieces(pieceIdsByConnection: RoutablePieces["pieceIdsByConnection"], pieceRoutes: Routes): Routes
```

The routes of the whole connections from those of their pieces; a connection with a piece missing is left out.

<a id="interface-splitAtBorders"></a>

**`splitAtBorders`** · `src/frontend/features/factory/panel/planGraph/planGraphCrossings.ts:35-56` · function · ×1 files · ×1 uses

```ts
export function splitAtBorders(cards: readonly PlacedCard[], connections: readonly DiagramConnection[]): RoutablePieces
```

<a id="interface-RoutablePieces"></a>

**`RoutablePieces`** · `src/frontend/features/factory/panel/planGraph/planGraphCrossings.ts:15-22` · interface · ×0 files · ×0 uses

```ts
export interface RoutablePieces
```
