# `src/frontend/features/factory/panel/planGraph/planGraphLayout.ts`

Computes where each card of the plan graph lies: dependencies run left to right, an open card frames its contents.

A pure calculation from ids, connections and fixed sizes, so the graph is final in its first frame without measuring anything on screen. Cards joined by connections are drawn as columns, groups stack below each other, and unconnected cards follow in a compact block. When a wave waits for a wave of another open plan, its whole plan lies right of the other one.

Consumes:
- The visible cards, each parent before its children, and the connections between them, also across parents
- The clearance and line spacing of left-to-right routing, to size the gap between columns

Provides:
- Absolute position and size of every card given
- The card and frame sizes that the card drawing and the connection routing rely on
- Columns that line up across the groups of a frame, with one gap that widens with the lines in the busiest gap

Invariants:
- Children may be passed only for an open parent listed before them: otherwise the layout throws
- The links between siblings it lays out by must have no loop: one that would close a loop is skipped when they are collected, else building the layers fails
- Order and columns follow from ids and connections, never from sizes, so opening a card moves its siblings but does not reorder them

Facts:
- The height of a closed card is just enough for the text lines of the card drawing at normal size: a smaller one cuts them
- The gap between cards of a column must exceed twice the routing clearance, else no line passes between them
- A connection between cards of different parents counts as one between the sibling frames that hold its ends; one to an absent card is ignored
- Several connections between the contents of two frames count as one line when the gap between columns is sized
- A connection that skips a column reserves a lane there, so its line does not run behind a card; connections to one target share their lanes, and neighbouring lanes share one card's height
- Crossings are reduced by a heuristic with a fixed number of rounds, not eliminated

## Directory

- [`src/frontend/features/factory/panel/planGraph/`](../planGraph.md)

## Imports

- [`src/frontend/features/factory/panel/planGraph/planGraphModel.ts`](planGraphModel.ts.md)
- [`src/frontend/lib/domain/edgeRouting.ts`](../../../../lib/domain/edgeRouting.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/planGraph/PlanGraphCard.tsx`](PlanGraphCard.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/PlanGraphSurface.tsx`](PlanGraphSurface.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/planGraphCrossings.ts`](planGraphCrossings.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CARD_SIZE`](#interface-CARD_SIZE) | constant | ×2 | ×3 | A closed card, the same for plans, waves and tasks: its state, a title of up to two lines, one line on what goes on and… | `src/frontend/features/factory/panel/planGraph/planGraphLayout.ts:30` |
| [`FRAME_HEADER_HEIGHT`](#interface-FRAME_HEADER_HEIGHT) | constant | ×1 | ×1 | An open card keeps its title and one line with the rest in this strip, its children sit below. | `src/frontend/features/factory/panel/planGraph/planGraphLayout.ts:32` |
| [`FRAME_PADDING`](#interface-FRAME_PADDING) | constant | ×1 | ×1 | Free on all four sides of an open card's children, also below its header: connections around the outer cards run here. | `src/frontend/features/factory/panel/planGraph/planGraphLayout.ts:35` |
| [`PlacedCard`](#interface-PlacedCard) | interface | ×1 | ×4 | Absolute position; same shape the shared diagram parts nest. | `src/frontend/features/factory/panel/planGraph/planGraphLayout.ts:18` |
| [`layoutPlanGraph`](#interface-layoutPlanGraph) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/planGraph/planGraphLayout.ts:44-62` |
| [`LayoutCard`](#interface-LayoutCard) | interface | ×0 | ×0 |  | `src/frontend/features/factory/panel/planGraph/planGraphLayout.ts:15` |
| [`LayoutConnection`](#interface-LayoutConnection) | interface | ×0 | ×0 |  | `src/frontend/features/factory/panel/planGraph/planGraphLayout.ts:16` |

<a id="interface-CARD_SIZE"></a>

**`CARD_SIZE`** · `src/frontend/features/factory/panel/planGraph/planGraphLayout.ts:30` · constant · ×2 files · ×3 uses

```ts
export const CARD_SIZE: Size
```

A closed card, the same for plans, waves and tasks: its state, a title of up to two lines, one line on what goes on and one with figures.

<a id="interface-FRAME_HEADER_HEIGHT"></a>

**`FRAME_HEADER_HEIGHT`** · `src/frontend/features/factory/panel/planGraph/planGraphLayout.ts:32` · constant · ×1 files · ×1 uses

```ts
export const FRAME_HEADER_HEIGHT
```

An open card keeps its title and one line with the rest in this strip, its children sit below.

<a id="interface-FRAME_PADDING"></a>

**`FRAME_PADDING`** · `src/frontend/features/factory/panel/planGraph/planGraphLayout.ts:35` · constant · ×1 files · ×1 uses

```ts
export const FRAME_PADDING
```

Free on all four sides of an open card's children, also below its header: connections around the outer cards run here.

<a id="interface-PlacedCard"></a>

**`PlacedCard`** · `src/frontend/features/factory/panel/planGraph/planGraphLayout.ts:18` · interface · ×1 files · ×4 uses

```ts
export interface PlacedCard
```

Absolute position; same shape the shared diagram parts nest.

<a id="interface-layoutPlanGraph"></a>

**`layoutPlanGraph`** · `src/frontend/features/factory/panel/planGraph/planGraphLayout.ts:44-62` · function · ×1 files · ×1 uses

```ts
export function layoutPlanGraph(cards: readonly LayoutCard[], connections: readonly LayoutConnection[]): PlacedCard[]
```

<a id="interface-LayoutCard"></a>

**`LayoutCard`** · `src/frontend/features/factory/panel/planGraph/planGraphLayout.ts:15` · interface · ×0 files · ×0 uses

```ts
export interface LayoutCard
```

<a id="interface-LayoutConnection"></a>

**`LayoutConnection`** · `src/frontend/features/factory/panel/planGraph/planGraphLayout.ts:16` · interface · ×0 files · ×0 uses

```ts
export interface LayoutConnection
```
