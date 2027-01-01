# `src/frontend/features/factory/panel/fastLaneCards.ts`

Turns factory tasks started outside a plan into cards of the Plans tab's Building and Landed sections

Consumes:
- The listed tasks of a repository and the ids already shown as task lines of idea or plan cards

Provides:
- Cards with state words, status dot, cost and a one-agent plan tree, so they render like plan cards

Invariants:
- Only tasks without a wave get a card

Facts:
- Done tasks with a merge are Landed, all others Building
- Finished tasks show for 7 days after their last change; active ones always
- An interrupted task gets the blocked dot and never counts as finished
- The agent's name is the launch model's last path segment, else the task's role

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/features/factory/panel/brainstormOverview.ts`](brainstormOverview.ts.md)
- [`src/frontend/features/factory/panel/planGraph/planGraphModel.ts`](planGraph/planGraphModel.ts.md)
- [`src/frontend/features/factory/panel/planStatus.ts`](planStatus.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../../lib/domain/factory.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/FactorySidebar.tsx`](FactorySidebar.tsx.md)
- [`src/frontend/features/factory/panel/FactoryTree.tsx`](FactoryTree.tsx.md)
- [`src/frontend/features/factory/panel/factoryList.ts`](factoryList.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FastLaneCard`](#interface-FastLaneCard) | interface | ×2 | ×2 |  | `src/frontend/features/factory/panel/fastLaneCards.ts:11-21` |
| [`FastLaneSections`](#interface-FastLaneSections) | interface | ×1 | ×1 |  | `src/frontend/features/factory/panel/fastLaneCards.ts:23-28` |
| [`fastLaneSections`](#interface-fastLaneSections) | function | ×1 | ×1 | Newest change first, without the tasks of `shownIds`; finished ones only for `RECENT_DAYS` after their last change. | `src/frontend/features/factory/panel/fastLaneCards.ts:65-76` |
| [`shownTaskIds`](#interface-shownTaskIds) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/fastLaneCards.ts:58-62` |

<a id="interface-FastLaneCard"></a>

**`FastLaneCard`** · `src/frontend/features/factory/panel/fastLaneCards.ts:11-21` · interface · ×2 files · ×2 uses

```ts
export interface FastLaneCard
```

<a id="interface-FastLaneSections"></a>

**`FastLaneSections`** · `src/frontend/features/factory/panel/fastLaneCards.ts:23-28` · interface · ×1 files · ×1 uses

```ts
export interface FastLaneSections
```

<a id="interface-fastLaneSections"></a>

**`fastLaneSections`** · `src/frontend/features/factory/panel/fastLaneCards.ts:65-76` · function · ×1 files · ×1 uses

```ts
export function fastLaneSections(tasks: readonly FactoryTask[], nowMs: number, shownIds: ReadonlySet<string>): FastLaneSections
```

Newest change first, without the tasks of `shownIds`; finished ones only for `RECENT_DAYS` after their last change.

<a id="interface-shownTaskIds"></a>

**`shownTaskIds`** · `src/frontend/features/factory/panel/fastLaneCards.ts:58-62` · function · ×1 files · ×1 uses

```ts
export function shownTaskIds(cards: readonly OverviewCard[]): Set<string>
```
