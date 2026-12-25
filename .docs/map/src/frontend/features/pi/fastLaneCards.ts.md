# `src/frontend/features/pi/fastLaneCards.ts`

Builds the Plans tab's cards for single factory tasks started outside a plan, as building or landed

Fast-lane tasks are started directly, without a plan and its waves, so no plan card would show them. This pure model turns the factory's task list into cards of their own and gives each a one-agent plan tree, so they render like plan cards.

Consumes:
- The parsed `tasks.list` answer of the factory
- The brainstorm overview's cards, to leave out tasks already shown there
- The shared task state words, shown in lower case

Provides:
- The cards of the Building and Landed sections, newest change first
- The ids of the tasks already shown as lines of idea or plan cards

Invariants:
- Only tasks without a wave get a card, and none that an idea or plan card already shows
- Active tasks always show; finished ones only for seven days after their last change

Facts:
- A task that is done but not merged, or cancelled, sits under Building until it ages out
- An interrupted task (no living runner) counts as unfinished and blocked, whatever its state says

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/pi/brainstormOverview.ts`](brainstormOverview.ts.md)
- [`src/frontend/features/pi/planTree.ts`](planTree.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)

## Imported by

- [`src/frontend/features/pi/BrainstormCards.tsx`](BrainstormCards.tsx.md)
- [`src/frontend/features/pi/FactorySidebar.tsx`](FactorySidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FastLaneCard`](#interface-FastLaneCard) | interface | ×2 | ×3 |  | `src/frontend/features/pi/fastLaneCards.ts:17-31` |
| [`FastLaneSections`](#interface-FastLaneSections) | interface | ×1 | ×1 |  | `src/frontend/features/pi/fastLaneCards.ts:33-36` |
| [`fastLaneSections`](#interface-fastLaneSections) | function | ×1 | ×1 | The fast-lane tasks of `tasks` not in `shownIds` as cards of the Building and Landed sections, newest change first. | `src/frontend/features/pi/fastLaneCards.ts:114-121` |
| [`shownTaskIds`](#interface-shownTaskIds) | function | ×1 | ×1 | The ids of the tasks the cards show as task lines: an idea's fast-lane tasks and a plan's wave tasks. | `src/frontend/features/pi/fastLaneCards.ts:106-111` |

<a id="interface-FastLaneCard"></a>

**`FastLaneCard`** · `src/frontend/features/pi/fastLaneCards.ts:17-31` · interface · ×2 files · ×3 uses

```ts
export interface FastLaneCard
```

<a id="interface-FastLaneSections"></a>

**`FastLaneSections`** · `src/frontend/features/pi/fastLaneCards.ts:33-36` · interface · ×1 files · ×1 uses

```ts
export interface FastLaneSections
```

<a id="interface-fastLaneSections"></a>

**`fastLaneSections`** · `src/frontend/features/pi/fastLaneCards.ts:114-121` · function · ×1 files · ×1 uses

```ts
export function fastLaneSections(tasks: readonly FactoryListedTask[], nowMs: number, shownIds: ReadonlySet<string>): FastLaneSections
```

The fast-lane tasks of `tasks` not in `shownIds` as cards of the Building and Landed sections, newest change first.

<a id="interface-shownTaskIds"></a>

**`shownTaskIds`** · `src/frontend/features/pi/fastLaneCards.ts:106-111` · function · ×1 files · ×1 uses

```ts
export function shownTaskIds(cards: readonly OverviewCard[]): Set<string>
```

The ids of the tasks the cards show as task lines: an idea's fast-lane tasks and a plan's wave tasks.
