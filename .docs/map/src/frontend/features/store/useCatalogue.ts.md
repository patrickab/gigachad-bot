# `src/frontend/features/store/useCatalogue.ts`

Loads the pages of a store tab's search and repeats them after something changed.

Consumes:
- The tab's paged search function

Provides:
- Loaded entries, load more, refresh and error

Invariants:
- One request runs at a time; a newer one aborts it and an aborted answer is dropped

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
| [`useCatalogue`](#interface-useCatalogue) | function | ×1 | ×1 | `catalogue` is null until the first answer or error is in; an error stands beside the entries loaded before it.… | `src/frontend/features/store/useCatalogue.ts:44-100` |

<a id="interface-useCatalogue"></a>

**`useCatalogue`** · `src/frontend/features/store/useCatalogue.ts:44-100` · function · ×1 files · ×1 uses

```ts
export function useCatalogue(search: StoreTab["search"], query: string, filter: string | undefined)
```

`catalogue` is null until the first answer or error is in; an error stands beside the entries loaded before it.
`refresh` keeps its identity and repeats the search shown now, also when called late.
