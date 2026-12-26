# `src/frontend/features/store/StoreTabView.tsx`

One tab of the store window: a search row, the list of entries and the selected entry's details.

Consumes:
- The tab's search, sorts, filters and detail view
- The paged catalogue loader

Provides:
- The tab's view

Facts:
- Text and filter are debounced together by 250 ms; sorting reorders only the loaded entries in the browser

## Directory

- [`src/frontend/features/store/`](../store.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/Skeleton.tsx`](../../components/ui/Skeleton.tsx.md)
- [`src/frontend/components/ui/StyledSelect.tsx`](../../components/ui/StyledSelect.tsx.md)
- [`src/frontend/features/store/StoreDetail.tsx`](StoreDetail.tsx.md)
- [`src/frontend/features/store/defineStoreTab.ts`](defineStoreTab.ts.md)
- [`src/frontend/features/store/useCatalogue.ts`](useCatalogue.ts.md)
- [`src/frontend/hooks/useDebouncedValue.ts`](../../hooks/useDebouncedValue.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/store/StoreWindow.tsx`](StoreWindow.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`StoreTabView`](#interface-StoreTabView) | function | ×1 | ×1 | `autoFocus` puts the focus into the search field as the tab first shows. | `src/frontend/features/store/StoreTabView.tsx:26-103` |

<a id="interface-StoreTabView"></a>

**`StoreTabView`** · `src/frontend/features/store/StoreTabView.tsx:26-103` · function · ×1 files · ×1 uses

```tsx
export function StoreTabView({ tab, autoFocus }: { tab: StoreTab; autoFocus: boolean })
```

`autoFocus` puts the focus into the search field as the tab first shows.
