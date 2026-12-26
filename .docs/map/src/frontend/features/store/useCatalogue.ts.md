# `src/frontend/features/store/useCatalogue.ts`

The loaded pages of one store tab's search: first page, loading more, and repeating the search after something changed.

## Directory

- [`src/frontend/features/store/`](../store.md)

## Imports

- [`src/frontend/features/store/defineStoreTab.ts`](defineStoreTab.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/store/StoreTabView.tsx`](StoreTabView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useCatalogue`](#interface-useCatalogue) | function | ×1 | ×1 | What `search` answers for `query` and `filter`, null until the first answer or error is in. | `src/frontend/features/store/useCatalogue.ts:49-105` |

<a id="interface-useCatalogue"></a>

**`useCatalogue`** · `src/frontend/features/store/useCatalogue.ts:49-105` · function · ×1 files · ×1 uses

```ts
export function useCatalogue(search: StoreTab["search"], query: string, filter: string | undefined)
```

What `search` answers for `query` and `filter`, null until the first answer or error is in.

- `error` stands beside the entries loaded before it
- `refresh` keeps its identity and always repeats the search shown now, also when an earlier entry's action calls it late
