# `src/frontend/features/factory/panel/factoryList.ts`

The groups of the factory's tree: which plan, idea or fast-lane task stands where, each once.

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/features/factory/panel/brainstormOverview.ts`](brainstormOverview.ts.md)
- [`src/frontend/features/factory/panel/fastLaneCards.ts`](fastLaneCards.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/FactorySidebar.tsx`](FactorySidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`GroupKey`](#interface-GroupKey) | type | ×1 | ×2 | `earlier` landed before the owner last looked, or at an unknown time. | `src/frontend/features/factory/panel/factoryList.ts:7` |
| [`ListEntry`](#interface-ListEntry) | type | ×1 | ×2 |  | `src/frontend/features/factory/panel/factoryList.ts:5` |
| [`listGroups`](#interface-listGroups) | function | ×1 | ×1 | `landedMsOf` is null for an entry whose landing time is unknown. Groups without entries are left out. | `src/frontend/features/factory/panel/factoryList.ts:14-32` |
| [`ListGroup`](#interface-ListGroup) | interface | ×0 | ×0 |  | `src/frontend/features/factory/panel/factoryList.ts:8` |

<a id="interface-GroupKey"></a>

**`GroupKey`** · `src/frontend/features/factory/panel/factoryList.ts:7` · type · ×1 files · ×2 uses

```ts
export type GroupKey
```

`earlier` landed before the owner last looked, or at an unknown time.

<a id="interface-ListEntry"></a>

**`ListEntry`** · `src/frontend/features/factory/panel/factoryList.ts:5` · type · ×1 files · ×2 uses

```ts
export type ListEntry
```

<a id="interface-listGroups"></a>

**`listGroups`** · `src/frontend/features/factory/panel/factoryList.ts:14-32` · function · ×1 files · ×1 uses

```ts
export function listGroups({ sections, fastLane, landedMsOf, lastLookMs }: {
  sections: readonly OverviewSection[]
  fastLane: FastLaneSections
  landedMsOf: (entry: ListEntry) => number | null
  lastLookMs: number
}): ListGroup[]
```

`landedMsOf` is null for an entry whose landing time is unknown. Groups without entries are left out.

<a id="interface-ListGroup"></a>

**`ListGroup`** · `src/frontend/features/factory/panel/factoryList.ts:8` · interface · ×0 files · ×0 uses

```ts
export interface ListGroup
```
