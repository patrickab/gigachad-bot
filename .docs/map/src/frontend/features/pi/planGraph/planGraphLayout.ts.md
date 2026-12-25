# `src/frontend/features/pi/planGraph/planGraphLayout.ts`

Computes where each card of the plan graph lies: dependencies run left to right, an open card frames its contents.

A pure calculation from ids, connections and fixed sizes, so the graph is final in its first frame without measuring anything on screen. Cards joined by connections are drawn as columns, groups stack below each other, and unconnected cards follow in a compact block.

Consumes:
- The visible cards, each parent before its children, and the connections between them

Provides:
- Absolute position and size of every card given
- The card and frame sizes that the card drawing and the connection routing rely on

Invariants:
- Children may be passed only for an open parent listed before them: otherwise the layout throws
- Connections between siblings must have no loop
- Order and columns follow from ids and connections, never from sizes, so opening a card moves its siblings but does not reorder them

Facts:
- The height of a closed card is just enough for the text lines of the card drawing at normal size: a smaller one cuts them
- A connection to an absent card or between cards of different parents is ignored
- A connection that skips a column reserves a card-high lane there, so its line does not run behind a card; connections of one source share their lanes
- Crossings are reduced by a heuristic with a fixed number of rounds, not eliminated

## Directory

- [`src/frontend/features/pi/planGraph/`](../planGraph.md)

## Imported by

- [`src/frontend/features/pi/planGraph/PlanGraphCard.tsx`](PlanGraphCard.tsx.md)
- [`src/frontend/features/pi/planGraph/PlanGraphSurface.tsx`](PlanGraphSurface.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CARD_SIZE`](#interface-CARD_SIZE) | constant | ×2 | ×3 | A closed card, the same for plans, waves and tasks: a title of up to two lines above a line with its state and one with… | `src/frontend/features/pi/planGraph/planGraphLayout.ts:23` |
| [`FRAME_HEADER_HEIGHT`](#interface-FRAME_HEADER_HEIGHT) | constant | ×1 | ×1 | An open card keeps its title and one line with state and figures in this strip, its children sit below. | `src/frontend/features/pi/planGraph/planGraphLayout.ts:25` |
| [`FRAME_PADDING`](#interface-FRAME_PADDING) | constant | ×1 | ×1 | Free on all four sides of an open card's children, also below its header: connections around the outer cards run here. | `src/frontend/features/pi/planGraph/planGraphLayout.ts:28` |
| [`PlacedCard`](#interface-PlacedCard) | interface | ×1 | ×4 | Absolute position; same shape the shared diagram parts nest. | `src/frontend/features/pi/planGraph/planGraphLayout.ts:11` |
| [`layoutPlanGraph`](#interface-layoutPlanGraph) | function | ×1 | ×1 |  | `src/frontend/features/pi/planGraph/planGraphLayout.ts:36-54` |
| [`LayoutCard`](#interface-LayoutCard) | interface | ×0 | ×0 |  | `src/frontend/features/pi/planGraph/planGraphLayout.ts:8` |
| [`LayoutConnection`](#interface-LayoutConnection) | interface | ×0 | ×0 |  | `src/frontend/features/pi/planGraph/planGraphLayout.ts:9` |

<a id="interface-CARD_SIZE"></a>

**`CARD_SIZE`** · `src/frontend/features/pi/planGraph/planGraphLayout.ts:23` · constant · ×2 files · ×3 uses

```ts
export const CARD_SIZE: Size
```

A closed card, the same for plans, waves and tasks: a title of up to two lines above a line with its state and one with its figures.

<a id="interface-FRAME_HEADER_HEIGHT"></a>

**`FRAME_HEADER_HEIGHT`** · `src/frontend/features/pi/planGraph/planGraphLayout.ts:25` · constant · ×1 files · ×1 uses

```ts
export const FRAME_HEADER_HEIGHT
```

An open card keeps its title and one line with state and figures in this strip, its children sit below.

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
