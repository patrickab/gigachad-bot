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

- [`src/frontend/lib/domain/brainstorm.ts`](../../../lib/domain/brainstorm.ts.md)

## Imported by

- [`src/frontend/features/pi/factory/ThreadItemPage.tsx`](ThreadItemPage.tsx.md)
- [`src/frontend/features/pi/factory/openItem.ts`](openItem.ts.md)
- [`src/frontend/features/pi/factory/snapFactoryView.tsx`](snapFactoryView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactoryItem`](#interface-FactoryItem) | interface | ×2 | ×2 |  | `src/frontend/features/pi/factory/factoryPaths.ts:5-11` |
| [`parseItemPath`](#interface-parseItemPath) | function | ×2 | ×2 |  | `src/frontend/features/pi/factory/factoryPaths.ts:19-22` |
| [`itemPath`](#interface-itemPath) | constant | ×1 | ×1 |  | `src/frontend/features/pi/factory/factoryPaths.ts:13-14` |

<a id="interface-FactoryItem"></a>

**`FactoryItem`** · `src/frontend/features/pi/factory/factoryPaths.ts:5-11` · interface · ×2 files · ×2 uses

```ts
export interface FactoryItem
```

<a id="interface-parseItemPath"></a>

**`parseItemPath`** · `src/frontend/features/pi/factory/factoryPaths.ts:19-22` · function · ×2 files · ×2 uses

```ts
export function parseItemPath(path: string): FactoryItem
```

<a id="interface-itemPath"></a>

**`itemPath`** · `src/frontend/features/pi/factory/factoryPaths.ts:13-14` · constant · ×1 files · ×1 uses

```ts
export const itemPath
```
