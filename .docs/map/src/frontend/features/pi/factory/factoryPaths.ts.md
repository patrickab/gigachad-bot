# `src/frontend/features/pi/factory/factoryPaths.ts`

Encodes and reads the path of a factory page: which entry, of which repository, changed from which thread.

Consumes:
- A brainstorm reference (repository and store) and a document target (entry, tab, view)

Provides:
- The path string, its parsing, a key that stays the same across tabs and views, and the id of the entry shown

Invariants:
- The thread is part of the path, so a page left open does not change plans as whatever thread is in front

Facts:
- The path is a JSON array; the view is stored only when it is `work`
- `all-plans` is the entry id of the graph of all plans

## Directory

- [`src/frontend/features/pi/factory/`](../factory.md)

## Imports

- [`src/frontend/features/factory/panel/brainstormDocument.ts`](../../factory/panel/brainstormDocument.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](../../../lib/domain/brainstorm.ts.md)

## Imported by

- [`src/frontend/features/pi/factory/FactoryOverview.tsx`](FactoryOverview.tsx.md)
- [`src/frontend/features/pi/factory/ThreadItemPage.tsx`](ThreadItemPage.tsx.md)
- [`src/frontend/features/pi/factory/snapFactoryView.tsx`](snapFactoryView.tsx.md)
- [`src/frontend/features/pi/session-page/SessionLog.tsx`](../session-page/SessionLog.tsx.md)
- [`src/frontend/features/pi/session-page/SessionOverview.tsx`](../session-page/SessionOverview.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`itemPath`](#interface-itemPath) | constant | ×5 | ×7 |  | `src/frontend/features/pi/factory/factoryPaths.ts:19-20` |
| [`ALL_PLANS`](#interface-ALL_PLANS) | constant | ×2 | ×2 | The `itemId` of the graph of all plans. | `src/frontend/features/pi/factory/factoryPaths.ts:17` |
| [`parseItemPath`](#interface-parseItemPath) | function | ×2 | ×2 |  | `src/frontend/features/pi/factory/factoryPaths.ts:25-28` |
| [`FactoryItem`](#interface-FactoryItem) | interface | ×1 | ×1 |  | `src/frontend/features/pi/factory/factoryPaths.ts:6-14` |
| [`itemKey`](#interface-itemKey) | constant | ×1 | ×1 | What stays the same while the page of an entry shows another part of it. | `src/frontend/features/pi/factory/factoryPaths.ts:23` |
| [`shownItemId`](#interface-shownItemId) | constant | ×1 | ×1 | The record or node a page is about: the part of a plan it shows, else the entry itself. | `src/frontend/features/pi/factory/factoryPaths.ts:31` |

<a id="interface-itemPath"></a>

**`itemPath`** · `src/frontend/features/pi/factory/factoryPaths.ts:19-20` · constant · ×5 files · ×7 uses

```ts
export const itemPath
```

<a id="interface-ALL_PLANS"></a>

**`ALL_PLANS`** · `src/frontend/features/pi/factory/factoryPaths.ts:17` · constant · ×2 files · ×2 uses

```ts
export const ALL_PLANS
```

The `itemId` of the graph of all plans.

<a id="interface-parseItemPath"></a>

**`parseItemPath`** · `src/frontend/features/pi/factory/factoryPaths.ts:25-28` · function · ×2 files · ×2 uses

```ts
export function parseItemPath(path: string): FactoryItem
```

<a id="interface-FactoryItem"></a>

**`FactoryItem`** · `src/frontend/features/pi/factory/factoryPaths.ts:6-14` · interface · ×1 files · ×1 uses

```ts
export interface FactoryItem
```

<a id="interface-itemKey"></a>

**`itemKey`** · `src/frontend/features/pi/factory/factoryPaths.ts:23` · constant · ×1 files · ×1 uses

```ts
export const itemKey
```

What stays the same while the page of an entry shows another part of it.

<a id="interface-shownItemId"></a>

**`shownItemId`** · `src/frontend/features/pi/factory/factoryPaths.ts:31` · constant · ×1 files · ×1 uses

```ts
export const shownItemId
```

The record or node a page is about: the part of a plan it shows, else the entry itself.
