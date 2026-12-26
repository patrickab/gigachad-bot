# `src/frontend/components/diagram/nestedNodes.ts`

Converts a diagram's nested cards between absolute positions and the parent-relative ones React Flow needs.

The app's diagrams store each card's absolute position, while React Flow, the library that draws them, places a nested card relative to its frame. This file translates both ways and merges a rebuilt diagram into the one on screen without disturbing what the user is doing.

Consumes:
- Cards with absolute positions and an optional parent id
- React Flow's live nodes, whose data says whether a card frames others

Provides:
- React Flow nodes with parents before their children, an order the connection routing relies on
- The live cards in absolute coordinates for routing, also in the middle of a drag
- A merge that keeps selection, measurements and drag state while everything else comes from the rebuilt list

Invariants:
- The merge starts from the rebuilt item and copies over only what React Flow owns; the other way round would keep keys left out on purpose, such as an old parent
- Parent links must not form a cycle: depth and position are found by following them to the top

Facts:
- A card being dragged keeps its whole live node, so an update in mid-drag does not pull it back
- A parent id that is not among the cards counts as no parent
- A card React Flow has not measured yet is routed at a fallback size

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
| [`FALLBACK_SIZE`](#interface-FALLBACK_SIZE) | constant | ×2 | ×3 | The size of a card React Flow has not measured yet, and of a card's first render. | `src/frontend/components/diagram/nestedNodes.ts:9` |
| [`NestableCard`](#interface-NestableCard) | interface | ×2 | ×4 |  | `src/frontend/components/diagram/nestedNodes.ts:11-19` |
| [`nestCards`](#interface-nestCards) | function | ×2 | ×2 | React Flow nodes for the cards, parents before their children; `contentOf` gives what placement does not decide, such… | `src/frontend/components/diagram/nestedNodes.ts:33-50` |
| [`RoutableNode`](#interface-RoutableNode) | type | ×1 | ×1 | A React Flow node whose data says whether it frames other cards, which connections may cross. | `src/frontend/components/diagram/nestedNodes.ts:30` |
| [`reconcile`](#interface-reconcile) | function | ×1 | ×2 | Rebuild flow items from the graph, carrying over only what React Flow owns. A blind replace clears selection and drops… | `src/frontend/components/diagram/nestedNodes.ts:77-88` |
| [`routeCards`](#interface-routeCards) | function | ×1 | ×1 | Live flow nodes as cards in absolute coordinates, so routing works across nesting levels mid-drag. A node React Flow… | `src/frontend/components/diagram/nestedNodes.ts:54-67` |
| [`NodePlacement`](#interface-NodePlacement) | interface | ×0 | ×0 | The part of a React Flow node that follows from where its card lies. | `src/frontend/components/diagram/nestedNodes.ts:22-27` |

<a id="interface-FALLBACK_SIZE"></a>

**`FALLBACK_SIZE`** · `src/frontend/components/diagram/nestedNodes.ts:9` · constant · ×2 files · ×3 uses

```ts
export const FALLBACK_SIZE
```

The size of a card React Flow has not measured yet, and of a card's first render.

<a id="interface-NestableCard"></a>

**`NestableCard`** · `src/frontend/components/diagram/nestedNodes.ts:11-19` · interface · ×2 files · ×4 uses

```ts
export interface NestableCard
```

<a id="interface-nestCards"></a>

**`nestCards`** · `src/frontend/components/diagram/nestedNodes.ts:33-50` · function · ×2 files · ×2 uses

```ts
export function nestCards<Card extends NestableCard, Content extends object>(cards: readonly Card[], contentOf: (card: Card) => Content): Array<Content & NodePlacement>
```

React Flow nodes for the cards, parents before their children; `contentOf` gives what placement does not decide, such as `type` and `data`.

<a id="interface-RoutableNode"></a>

**`RoutableNode`** · `src/frontend/components/diagram/nestedNodes.ts:30` · type · ×1 files · ×1 uses

```ts
export type RoutableNode
```

A React Flow node whose data says whether it frames other cards, which connections may cross.

<a id="interface-reconcile"></a>

**`reconcile`** · `src/frontend/components/diagram/nestedNodes.ts:77-88` · function · ×1 files · ×2 uses

```ts
export function reconcile<T extends { id: string }>(current: T[], next: T[]): T[]
```

Rebuild flow items from the graph, carrying over only what React Flow owns. A
blind replace clears selection and drops measurements on every edit, making
edges jump and handles fade mid-interaction. Merging the other way round is
just as wrong: it would keep keys the rebuilt item deliberately omits, e.g. a
stale `parentId` after a node is dropped out of its frame.

<a id="interface-routeCards"></a>

**`routeCards`** · `src/frontend/components/diagram/nestedNodes.ts:54-67` · function · ×1 files · ×1 uses

```ts
export function routeCards(nodes: readonly RoutableNode[]): RouteCard[]
```

Live flow nodes as cards in absolute coordinates, so routing works across nesting levels mid-drag.
A node React Flow has not measured yet counts at FALLBACK_SIZE.

<a id="interface-NodePlacement"></a>

**`NodePlacement`** · `src/frontend/components/diagram/nestedNodes.ts:22-27` · interface · ×0 files · ×0 uses

```ts
export interface NodePlacement
```

The part of a React Flow node that follows from where its card lies.
