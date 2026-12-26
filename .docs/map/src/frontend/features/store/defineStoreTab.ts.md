# `src/frontend/features/store/defineStoreTab.ts`

What a tab of the store window has to provide (contract store-window): a catalogue to search and a view of one entry.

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
| [`StoreEntry`](#interface-StoreEntry) | interface | ×5 | ×6 |  | `src/frontend/features/store/defineStoreTab.ts:7-17` |
| [`StoreTab`](#interface-StoreTab) | interface | ×5 | ×7 |  | `src/frontend/features/store/defineStoreTab.ts:52-66` |
| [`StorePage`](#interface-StorePage) | interface | ×2 | ×2 |  | `src/frontend/features/store/defineStoreTab.ts:27-35` |
| [`StoreRequest`](#interface-StoreRequest) | interface | ×2 | ×2 |  | `src/frontend/features/store/defineStoreTab.ts:19-25` |
| [`defineStoreTab`](#interface-defineStoreTab) | function | ×2 | ×2 | A tab whose entries have fields of their own, as an element of the window's list of tabs. | `src/frontend/features/store/defineStoreTab.ts:69-72` |
| [`StoreFilter`](#interface-StoreFilter) | interface | ×1 | ×1 |  | `src/frontend/features/store/defineStoreTab.ts:47-50` |
| [`StoreOption`](#interface-StoreOption) | interface | ×0 | ×0 |  | `src/frontend/features/store/defineStoreTab.ts:37-40` |
| [`StoreSort`](#interface-StoreSort) | interface | ×0 | ×0 |  | `src/frontend/features/store/defineStoreTab.ts:42-45` |

<a id="interface-StoreEntry"></a>

**`StoreEntry`** · `src/frontend/features/store/defineStoreTab.ts:7-17` · interface · ×5 files · ×6 uses

```ts
export interface StoreEntry
```

<a id="interface-StoreTab"></a>

**`StoreTab`** · `src/frontend/features/store/defineStoreTab.ts:52-66` · interface · ×5 files · ×7 uses

```ts
export interface StoreTab<Entry extends StoreEntry = StoreEntry>
```

<a id="interface-StorePage"></a>

**`StorePage`** · `src/frontend/features/store/defineStoreTab.ts:27-35` · interface · ×2 files · ×2 uses

```ts
export interface StorePage<Entry extends StoreEntry = StoreEntry>
```

<a id="interface-StoreRequest"></a>

**`StoreRequest`** · `src/frontend/features/store/defineStoreTab.ts:19-25` · interface · ×2 files · ×2 uses

```ts
export interface StoreRequest
```

<a id="interface-defineStoreTab"></a>

**`defineStoreTab`** · `src/frontend/features/store/defineStoreTab.ts:69-72` · function · ×2 files · ×2 uses

```ts
export function defineStoreTab<Entry extends StoreEntry>(tab: StoreTab<Entry>): StoreTab
```

A tab whose entries have fields of their own, as an element of the window's list of tabs.

<a id="interface-StoreFilter"></a>

**`StoreFilter`** · `src/frontend/features/store/defineStoreTab.ts:47-50` · interface · ×1 files · ×1 uses

```ts
export interface StoreFilter extends StoreOption
```

<a id="interface-StoreOption"></a>

**`StoreOption`** · `src/frontend/features/store/defineStoreTab.ts:37-40` · interface · ×0 files · ×0 uses

```ts
export interface StoreOption
```

<a id="interface-StoreSort"></a>

**`StoreSort`** · `src/frontend/features/store/defineStoreTab.ts:42-45` · interface · ×0 files · ×0 uses

```ts
export interface StoreSort<Entry extends StoreEntry = StoreEntry> extends StoreOption
```
