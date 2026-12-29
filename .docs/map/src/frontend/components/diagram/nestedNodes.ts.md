# `src/frontend/components/diagram/nestedNodes.ts`

Converts a diagram's nested cards between absolute positions and the parent-relative ones React Flow needs.

The app's diagrams store each card's absolute position, while React Flow, the library that draws them, places a nested card relative to its frame. This file translates both ways and merges a rebuilt diagram into the one on screen without disturbing what the user is doing.

Consumes:
- Cards with absolute positions and an optional parent id
- React Flow's live nodes, whose data says whether a card frames others

Provides:
- React Flow nodes with parents before their children, an order the connection routing relies on
- The absolute position of any live flow node, which routing and the surface camera share
- The live cards in absolute coordinates for routing, also in the middle of a drag
- A merge that keeps selection, measurements and drag state while everything else comes from the rebuilt list

Invariants:
- The merge starts from the rebuilt item and copies over only what React Flow owns; the other way round would keep keys left out on purpose, such as an old parent
- Parent links must not form a cycle: depth and position are found by following them to the top

Facts:
- A card being dragged keeps its whole live node, so an update in mid-drag does not pull it back
- A parent id that is not among the cards counts as no parent
- A card React Flow has not measured yet is routed at a fallback size
- The merge (`reconcile`) is for editable diagrams; read-only ones keep unchanged items with `useUnchangedItems` instead

## Directory

- [`src/frontend/components/diagram/`](../diagram.md)

## Imports

- [`src/frontend/lib/domain/edgeRouting.ts`](../../lib/domain/edgeRouting.ts.md)

## Imported by

- [`src/frontend/components/diagram/useConnectionRoutes.ts`](useConnectionRoutes.ts.md)
- [`src/frontend/components/diagram/useSurfaceCamera.ts`](useSurfaceCamera.ts.md)
- [`src/frontend/features/editor/architecture/ArchitectureDiagramSurface.tsx`](../../features/editor/architecture/ArchitectureDiagramSurface.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureNodeCard.tsx`](../../features/editor/architecture/ArchitectureNodeCard.tsx.md)
- [`src/frontend/features/editor/architecture/architectureFlow.ts`](../../features/editor/architecture/architectureFlow.ts.md)
- [`src/frontend/features/factory/panel/planGraph/PlanGraphSurface.tsx`](../../features/factory/panel/planGraph/PlanGraphSurface.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/planGraphCrossings.ts`](../../features/factory/panel/planGraph/planGraphCrossings.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FALLBACK_SIZE`](#interface-FALLBACK_SIZE) | constant | ×2 | ×3 | The size of a card not measured yet. | `src/frontend/components/diagram/nestedNodes.ts:7` |
| [`NestableCard`](#interface-NestableCard) | interface | ×2 | ×4 |  | `src/frontend/components/diagram/nestedNodes.ts:9-17` |
| [`nestCards`](#interface-nestCards) | function | ×2 | ×2 | React Flow nodes for the cards, parents before their children; `contentOf` gives the rest, such as `type` and `data`. | `src/frontend/components/diagram/nestedNodes.ts:30-47` |
| [`RoutableNode`](#interface-RoutableNode) | type | ×1 | ×1 | `compound`: frames other cards, so connections may cross it. | `src/frontend/components/diagram/nestedNodes.ts:27` |
| [`absolutePositions`](#interface-absolutePositions) | function | ×1 | ×1 | Looks up the absolute position of a flow node among `nodes`; a parent that is not among them counts as none. | `src/frontend/components/diagram/nestedNodes.ts:50-59` |
| [`reconcile`](#interface-reconcile) | function | ×1 | ×2 | The `next` items with the selection, measurements and drags of the `current` ones; an item being dragged stays as it is. | `src/frontend/components/diagram/nestedNodes.ts:75-86` |
| [`routeCards`](#interface-routeCards) | function | ×1 | ×1 | Live flow nodes as cards in absolute coordinates. | `src/frontend/components/diagram/nestedNodes.ts:62-69` |
| [`NodePlacement`](#interface-NodePlacement) | interface | ×0 | ×0 |  | `src/frontend/components/diagram/nestedNodes.ts:19-24` |

<a id="interface-FALLBACK_SIZE"></a>

**`FALLBACK_SIZE`** · `src/frontend/components/diagram/nestedNodes.ts:7` · constant · ×2 files · ×3 uses

```ts
export const FALLBACK_SIZE
```

The size of a card not measured yet.

<a id="interface-NestableCard"></a>

**`NestableCard`** · `src/frontend/components/diagram/nestedNodes.ts:9-17` · interface · ×2 files · ×4 uses

```ts
export interface NestableCard
```

<a id="interface-nestCards"></a>

**`nestCards`** · `src/frontend/components/diagram/nestedNodes.ts:30-47` · function · ×2 files · ×2 uses

```ts
export function nestCards<Card extends NestableCard, Content extends object>(cards: readonly Card[], contentOf: (card: Card) => Content): Array<Content & NodePlacement>
```

React Flow nodes for the cards, parents before their children; `contentOf` gives the rest, such as `type` and `data`.

<a id="interface-RoutableNode"></a>

**`RoutableNode`** · `src/frontend/components/diagram/nestedNodes.ts:27` · type · ×1 files · ×1 uses

```ts
export type RoutableNode
```

`compound`: frames other cards, so connections may cross it.

<a id="interface-absolutePositions"></a>

**`absolutePositions`** · `src/frontend/components/diagram/nestedNodes.ts:50-59` · function · ×1 files · ×1 uses

```ts
export function absolutePositions(nodes: readonly Node[]): (node: Node) => Point
```

Looks up the absolute position of a flow node among `nodes`; a parent that is not among them counts as none.

<a id="interface-reconcile"></a>

**`reconcile`** · `src/frontend/components/diagram/nestedNodes.ts:75-86` · function · ×1 files · ×2 uses

```ts
export function reconcile<T extends { id: string }>(current: T[], next: T[]): T[]
```

The `next` items with the selection, measurements and drags of the `current` ones; an item being dragged stays as it is.

<a id="interface-routeCards"></a>

**`routeCards`** · `src/frontend/components/diagram/nestedNodes.ts:62-69` · function · ×1 files · ×1 uses

```ts
export function routeCards(nodes: readonly RoutableNode[]): RouteCard[]
```

Live flow nodes as cards in absolute coordinates.

<a id="interface-NodePlacement"></a>

**`NodePlacement`** · `src/frontend/components/diagram/nestedNodes.ts:19-24` · interface · ×0 files · ×0 uses

```ts
export interface NodePlacement
```
