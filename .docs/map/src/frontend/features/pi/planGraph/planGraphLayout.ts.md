# `src/frontend/features/pi/planGraph/planGraphLayout.ts`

Places the cards of the plan graph (plans, their waves, their tasks): dependencies run left to right, an open card…

## Directory

- [`src/frontend/features/pi/planGraph/`](../planGraph.md)

## Imported by

- [`src/frontend/features/pi/planGraph/PlanGraphCard.tsx`](PlanGraphCard.tsx.md)
- [`src/frontend/features/pi/planGraph/PlanGraphSurface.tsx`](PlanGraphSurface.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CARD_SIZE`](#interface-CARD_SIZE) | constant | ×1 | ×2 | A closed card, the same for plans, waves and tasks: a title of up to three lines above a line with state and progress. | `src/frontend/features/pi/planGraph/planGraphLayout.ts:23` |
| [`FRAME_HEADER_HEIGHT`](#interface-FRAME_HEADER_HEIGHT) | constant | ×1 | ×1 | An open card keeps its card face in this strip, its children sit below. | `src/frontend/features/pi/planGraph/planGraphLayout.ts:25` |
| [`FRAME_PADDING`](#interface-FRAME_PADDING) | constant | ×1 | ×1 | Free on all four sides of an open card's children, also below its header: connections around the outer cards run here. | `src/frontend/features/pi/planGraph/planGraphLayout.ts:28` |
| [`PlacedCard`](#interface-PlacedCard) | interface | ×1 | ×4 | Absolute position; same shape the shared diagram parts nest. | `src/frontend/features/pi/planGraph/planGraphLayout.ts:11` |
| [`layoutPlanGraph`](#interface-layoutPlanGraph) | function | ×1 | ×1 |  | `src/frontend/features/pi/planGraph/planGraphLayout.ts:36-54` |
| [`LayoutCard`](#interface-LayoutCard) | interface | ×0 | ×0 |  | `src/frontend/features/pi/planGraph/planGraphLayout.ts:8` |
| [`LayoutConnection`](#interface-LayoutConnection) | interface | ×0 | ×0 |  | `src/frontend/features/pi/planGraph/planGraphLayout.ts:9` |

<a id="interface-CARD_SIZE"></a>

**`CARD_SIZE`** · `src/frontend/features/pi/planGraph/planGraphLayout.ts:23` · constant · ×1 files · ×2 uses

```ts
export const CARD_SIZE: Size
```

A closed card, the same for plans, waves and tasks: a title of up to three lines above a line with state and progress.

<a id="interface-FRAME_HEADER_HEIGHT"></a>

**`FRAME_HEADER_HEIGHT`** · `src/frontend/features/pi/planGraph/planGraphLayout.ts:25` · constant · ×1 files · ×1 uses

```ts
export const FRAME_HEADER_HEIGHT
```

An open card keeps its card face in this strip, its children sit below.

<a id="interface-FRAME_PADDING"></a>

**`FRAME_PADDING`** · `src/frontend/features/pi/planGraph/planGraphLayout.ts:28` · constant · ×1 files · ×1 uses

```ts
export const FRAME_PADDING
```

Free on all four sides of an open card's children, also below its header: connections around the outer cards run here.

<a id="interface-PlacedCard"></a>

**`PlacedCard`** · `src/frontend/features/pi/planGraph/planGraphLayout.ts:11` · interface · ×1 files · ×4 uses

```ts
export interface PlacedCard
```

Absolute position; same shape the shared diagram parts nest.

<a id="interface-layoutPlanGraph"></a>

**`layoutPlanGraph`** · `src/frontend/features/pi/planGraph/planGraphLayout.ts:36-54` · function · ×1 files · ×1 uses

```ts
export function layoutPlanGraph(cards: readonly LayoutCard[], connections: readonly LayoutConnection[]): PlacedCard[]
```

<a id="interface-LayoutCard"></a>

**`LayoutCard`** · `src/frontend/features/pi/planGraph/planGraphLayout.ts:8` · interface · ×0 files · ×0 uses

```ts
export interface LayoutCard
```

<a id="interface-LayoutConnection"></a>

**`LayoutConnection`** · `src/frontend/features/pi/planGraph/planGraphLayout.ts:9` · interface · ×0 files · ×0 uses

```ts
export interface LayoutConnection
```
