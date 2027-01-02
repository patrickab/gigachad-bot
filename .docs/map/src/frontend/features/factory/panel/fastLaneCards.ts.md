# `src/frontend/features/factory/panel/fastLaneCards.ts`

Turns factory tasks started outside a plan into cards of the Building, Landed and Parked sections.

Consumes:
- The listed tasks of a repository and the ids already shown as task lines of idea or plan cards
- The shared rule for the state a task shows, whether it is final and how it looks

Provides:
- Cards with state words, status dot, agent handle and times, sorted newest change first

Invariants:
- Only tasks without a wave and not shown on another card get a card

Facts:
- Unfinished tasks are Building, done tasks with a merge Landed, other finished ones (cancelled, or done without a merge) Parked
- Finished tasks show for 7 days after their last change; unfinished ones always
- An interrupted task shows as interrupted and never counts as finished

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/features/factory/panel/brainstormOverview.ts`](brainstormOverview.ts.md)
- [`src/frontend/features/factory/panel/planGraph/planGraphModel.ts`](planGraph/planGraphModel.ts.md)
- [`src/frontend/features/factory/panel/taskLook.ts`](taskLook.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../../lib/domain/factory.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/FactorySidebar.tsx`](FactorySidebar.tsx.md)
- [`src/frontend/features/factory/panel/FactoryTree.tsx`](FactoryTree.tsx.md)
- [`src/frontend/features/factory/panel/factoryList.ts`](factoryList.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FastLaneCard`](#interface-FastLaneCard) | interface | ×2 | ×2 |  | `src/frontend/features/factory/panel/fastLaneCards.ts:10-20` |
| [`FastLaneSections`](#interface-FastLaneSections) | interface | ×1 | ×1 |  | `src/frontend/features/factory/panel/fastLaneCards.ts:22-27` |
| [`fastLaneSections`](#interface-fastLaneSections) | function | ×1 | ×1 | Newest change first, without the tasks of `shownIds`; finished ones only for `RECENT_DAYS` after their last change. | `src/frontend/features/factory/panel/fastLaneCards.ts:54-65` |
| [`shownTaskIds`](#interface-shownTaskIds) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/fastLaneCards.ts:47-51` |

<a id="interface-FastLaneCard"></a>

**`FastLaneCard`** · `src/frontend/features/factory/panel/fastLaneCards.ts:10-20` · interface · ×2 files · ×2 uses

```ts
export interface FastLaneCard
```

<a id="interface-FastLaneSections"></a>

**`FastLaneSections`** · `src/frontend/features/factory/panel/fastLaneCards.ts:22-27` · interface · ×1 files · ×1 uses

```ts
export interface FastLaneSections
```

<a id="interface-fastLaneSections"></a>

**`fastLaneSections`** · `src/frontend/features/factory/panel/fastLaneCards.ts:54-65` · function · ×1 files · ×1 uses

```ts
export function fastLaneSections(tasks: readonly FactoryTask[], nowMs: number, shownIds: ReadonlySet<string>): FastLaneSections
```

Newest change first, without the tasks of `shownIds`; finished ones only for `RECENT_DAYS` after their last change.

<a id="interface-shownTaskIds"></a>

**`shownTaskIds`** · `src/frontend/features/factory/panel/fastLaneCards.ts:47-51` · function · ×1 files · ×1 uses

```ts
export function shownTaskIds(cards: readonly OverviewCard[]): Set<string>
```
