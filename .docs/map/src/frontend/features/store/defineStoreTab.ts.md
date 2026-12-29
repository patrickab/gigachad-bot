# `src/frontend/features/store/defineStoreTab.ts`

Defines what a tab of the store window must provide: a searchable catalogue and a view of one entry.

Provides:
- The tab contract: paged search, optional sorts, filters and extra control, and a detail component
- A helper that turns a tab with its own entry type into a generic one

Invariants:
- `search` may be called again at any time, so it changes nothing; it rejects with an `Error` whose message is shown
- The window hands `Detail` and `compare` the very objects `search` returned: the helper's type cast rests on this
- Entry ids are unique within a tab

Facts:
- The first sort and the first filter are the defaults

## Directory

- [`src/frontend/features/store/`](../store.md)

## Imported by

- [`src/frontend/features/store/LibraryDetail.tsx`](LibraryDetail.tsx.md)
- [`src/frontend/features/store/StoreDetail.tsx`](StoreDetail.tsx.md)
- [`src/frontend/features/store/StoreTabView.tsx`](StoreTabView.tsx.md)
- [`src/frontend/features/store/StoreWindow.tsx`](StoreWindow.tsx.md)
- [`src/frontend/features/store/libraryTabs.tsx`](libraryTabs.tsx.md)
- [`src/frontend/features/store/piPackages.tsx`](piPackages.tsx.md)
- [`src/frontend/features/store/storeTabs.ts`](storeTabs.ts.md)
- [`src/frontend/features/store/useCatalogue.ts`](useCatalogue.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`StoreEntry`](#interface-StoreEntry) | interface | ×5 | ×6 |  | `src/frontend/features/store/defineStoreTab.ts:6-15` |
| [`StoreTab`](#interface-StoreTab) | interface | ×5 | ×7 |  | `src/frontend/features/store/defineStoreTab.ts:49-62` |
| [`StorePage`](#interface-StorePage) | interface | ×2 | ×2 |  | `src/frontend/features/store/defineStoreTab.ts:25-32` |
| [`StoreRequest`](#interface-StoreRequest) | interface | ×2 | ×2 |  | `src/frontend/features/store/defineStoreTab.ts:17-23` |
| [`defineStoreTab`](#interface-defineStoreTab) | function | ×2 | ×2 |  | `src/frontend/features/store/defineStoreTab.ts:64-67` |
| [`StoreFilter`](#interface-StoreFilter) | interface | ×1 | ×1 |  | `src/frontend/features/store/defineStoreTab.ts:44-47` |
| [`StoreOption`](#interface-StoreOption) | interface | ×0 | ×0 |  | `src/frontend/features/store/defineStoreTab.ts:34-37` |
| [`StoreSort`](#interface-StoreSort) | interface | ×0 | ×0 |  | `src/frontend/features/store/defineStoreTab.ts:39-42` |

<a id="interface-StoreEntry"></a>

**`StoreEntry`** · `src/frontend/features/store/defineStoreTab.ts:6-15` · interface · ×5 files · ×6 uses

```ts
export interface StoreEntry
```

<a id="interface-StoreTab"></a>

**`StoreTab`** · `src/frontend/features/store/defineStoreTab.ts:49-62` · interface · ×5 files · ×7 uses

```ts
export interface StoreTab<Entry extends StoreEntry = StoreEntry>
```

<a id="interface-StorePage"></a>

**`StorePage`** · `src/frontend/features/store/defineStoreTab.ts:25-32` · interface · ×2 files · ×2 uses

```ts
export interface StorePage<Entry extends StoreEntry = StoreEntry>
```

<a id="interface-StoreRequest"></a>

**`StoreRequest`** · `src/frontend/features/store/defineStoreTab.ts:17-23` · interface · ×2 files · ×2 uses

```ts
export interface StoreRequest
```

<a id="interface-defineStoreTab"></a>

**`defineStoreTab`** · `src/frontend/features/store/defineStoreTab.ts:64-67` · function · ×2 files · ×2 uses

```ts
export function defineStoreTab<Entry extends StoreEntry>(tab: StoreTab<Entry>): StoreTab
```

<a id="interface-StoreFilter"></a>

**`StoreFilter`** · `src/frontend/features/store/defineStoreTab.ts:44-47` · interface · ×1 files · ×1 uses

```ts
export interface StoreFilter extends StoreOption
```

<a id="interface-StoreOption"></a>

**`StoreOption`** · `src/frontend/features/store/defineStoreTab.ts:34-37` · interface · ×0 files · ×0 uses

```ts
export interface StoreOption
```

<a id="interface-StoreSort"></a>

**`StoreSort`** · `src/frontend/features/store/defineStoreTab.ts:39-42` · interface · ×0 files · ×0 uses

```ts
export interface StoreSort<Entry extends StoreEntry = StoreEntry> extends StoreOption
```
