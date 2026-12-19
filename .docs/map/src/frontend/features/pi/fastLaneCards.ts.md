# `src/frontend/features/pi/fastLaneCards.ts`

The Plans tab's cards of fast-lane tasks: tasks started outside a plan's wave (`tasks.start`), from the parsed…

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
| [`FastLaneCard`](#interface-FastLaneCard) | interface | ×2 | ×3 |  | `src/frontend/features/pi/fastLaneCards.ts:17-33` |
| [`FastLaneSections`](#interface-FastLaneSections) | interface | ×1 | ×1 |  | `src/frontend/features/pi/fastLaneCards.ts:35-38` |
| [`fastLaneSections`](#interface-fastLaneSections) | function | ×1 | ×1 | The fast-lane tasks of `tasks` not in `shownIds` as cards of the Building and Landed sections, newest change first. | `src/frontend/features/pi/fastLaneCards.ts:117-124` |
| [`shownTaskIds`](#interface-shownTaskIds) | function | ×1 | ×1 | The ids of the tasks the cards show as task lines: an idea's fast-lane tasks and a plan's wave tasks. | `src/frontend/features/pi/fastLaneCards.ts:109-114` |

<a id="interface-FastLaneCard"></a>

**`FastLaneCard`** · `src/frontend/features/pi/fastLaneCards.ts:17-33` · interface · ×2 files · ×3 uses

```ts
export interface FastLaneCard
```

<a id="interface-FastLaneSections"></a>

**`FastLaneSections`** · `src/frontend/features/pi/fastLaneCards.ts:35-38` · interface · ×1 files · ×1 uses

```ts
export interface FastLaneSections
```

<a id="interface-fastLaneSections"></a>

**`fastLaneSections`** · `src/frontend/features/pi/fastLaneCards.ts:117-124` · function · ×1 files · ×1 uses

```ts
export function fastLaneSections(tasks: readonly FactoryListedTask[], nowMs: number, shownIds: ReadonlySet<string>): FastLaneSections
```

The fast-lane tasks of `tasks` not in `shownIds` as cards of the Building and Landed sections, newest change first.

<a id="interface-shownTaskIds"></a>

**`shownTaskIds`** · `src/frontend/features/pi/fastLaneCards.ts:109-114` · function · ×1 files · ×1 uses

```ts
export function shownTaskIds(cards: readonly OverviewCard[]): Set<string>
```

The ids of the tasks the cards show as task lines: an idea's fast-lane tasks and a plan's wave tasks.
