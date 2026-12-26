# `src/frontend/features/factory-panel/planGraph/planGraphLayout.ts`

Places the cards of the plan graph (plans, their waves, their tasks): dependencies run left to right, an open card…

## Directory

- [`src/frontend/features/factory-panel/planGraph/`](../planGraph.md)

## Imports

- [`src/frontend/lib/domain/edgeRouting.ts`](../../../lib/domain/edgeRouting.ts.md)

## Imported by

- [`src/frontend/features/factory-panel/planGraph/PlanGraphCard.tsx`](PlanGraphCard.tsx.md)
- [`src/frontend/features/factory-panel/planGraph/PlanGraphSurface.tsx`](PlanGraphSurface.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CARD_SIZE`](#interface-CARD_SIZE) | constant | ×2 | ×3 | A closed card, the same for plans, waves and tasks: its state, a title of up to two lines, one line on what goes on and… | `src/frontend/features/factory-panel/planGraph/planGraphLayout.ts:26` |
| [`FRAME_HEADER_HEIGHT`](#interface-FRAME_HEADER_HEIGHT) | constant | ×1 | ×1 | An open card keeps its title and one line with the rest in this strip, its children sit below. | `src/frontend/features/factory-panel/planGraph/planGraphLayout.ts:28` |
| [`FRAME_PADDING`](#interface-FRAME_PADDING) | constant | ×1 | ×1 | Free on all four sides of an open card's children, also below its header: connections around the outer cards run here. | `src/frontend/features/factory-panel/planGraph/planGraphLayout.ts:31` |
| [`layoutPlanGraph`](#interface-layoutPlanGraph) | function | ×1 | ×1 |  | `src/frontend/features/factory-panel/planGraph/planGraphLayout.ts:40-58` |
| [`LayoutCard`](#interface-LayoutCard) | interface | ×0 | ×0 |  | `src/frontend/features/factory-panel/planGraph/planGraphLayout.ts:11` |
| [`LayoutConnection`](#interface-LayoutConnection) | interface | ×0 | ×0 |  | `src/frontend/features/factory-panel/planGraph/planGraphLayout.ts:12` |
| [`PlacedCard`](#interface-PlacedCard) | interface | ×0 | ×0 | Absolute position; same shape the shared diagram parts nest. | `src/frontend/features/factory-panel/planGraph/planGraphLayout.ts:14` |

<a id="interface-CARD_SIZE"></a>

**`CARD_SIZE`** · `src/frontend/features/factory-panel/planGraph/planGraphLayout.ts:26` · constant · ×2 files · ×3 uses

```ts
export const CARD_SIZE: Size
```

A closed card, the same for plans, waves and tasks: its state, a title of up to two lines, one line on what goes on and one with figures.

<a id="interface-FRAME_HEADER_HEIGHT"></a>

**`FRAME_HEADER_HEIGHT`** · `src/frontend/features/factory-panel/planGraph/planGraphLayout.ts:28` · constant · ×1 files · ×1 uses

```ts
export const FRAME_HEADER_HEIGHT
```

An open card keeps its title and one line with the rest in this strip, its children sit below.

<a id="interface-FRAME_PADDING"></a>

**`FRAME_PADDING`** · `src/frontend/features/factory-panel/planGraph/planGraphLayout.ts:31` · constant · ×1 files · ×1 uses

```ts
export const FRAME_PADDING
```

Free on all four sides of an open card's children, also below its header: connections around the outer cards run here.

<a id="interface-layoutPlanGraph"></a>

**`layoutPlanGraph`** · `src/frontend/features/factory-panel/planGraph/planGraphLayout.ts:40-58` · function · ×1 files · ×1 uses

```ts
export function layoutPlanGraph(cards: readonly LayoutCard[], connections: readonly LayoutConnection[]): PlacedCard[]
```

<a id="interface-LayoutCard"></a>

**`LayoutCard`** · `src/frontend/features/factory-panel/planGraph/planGraphLayout.ts:11` · interface · ×0 files · ×0 uses

```ts
export interface LayoutCard
```

<a id="interface-LayoutConnection"></a>

**`LayoutConnection`** · `src/frontend/features/factory-panel/planGraph/planGraphLayout.ts:12` · interface · ×0 files · ×0 uses

```ts
export interface LayoutConnection
```

<a id="interface-PlacedCard"></a>

**`PlacedCard`** · `src/frontend/features/factory-panel/planGraph/planGraphLayout.ts:14` · interface · ×0 files · ×0 uses

```ts
export interface PlacedCard
```

Absolute position; same shape the shared diagram parts nest.
