# `src/frontend/features/store/StoreWindow.tsx`

The store's window: everything that can be browsed and installed, each kind in a tab.

Consumes:
- The list of store tabs from its caller

Provides:
- A window that keeps a visited tab's state until it closes

Facts:
- The window and `storeTabs.ts` load only through `LazyStoreWindow` (`features/settings/LazySettings.ts`), never statically from the start page, which would put them into its bundle

## Directory

- [`src/frontend/features/store/`](../store.md)

## Imports

- [`src/frontend/components/ui/ErrorBoundary.tsx`](../../components/ui/ErrorBoundary.tsx.md)
- [`src/frontend/components/ui/FloatingWindow.tsx`](../../components/ui/FloatingWindow.tsx.md)
- [`src/frontend/components/ui/PillTabs.tsx`](../../components/ui/PillTabs.tsx.md)
- [`src/frontend/features/store/StoreTabView.tsx`](StoreTabView.tsx.md)
- [`src/frontend/features/store/defineStoreTab.ts`](defineStoreTab.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/settings/LazySettings.ts`](../settings/LazySettings.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`StoreWindow`](#interface-StoreWindow) | function | ×0 | ×0 |  | `src/frontend/features/store/StoreWindow.tsx:14-59` |

<a id="interface-StoreWindow"></a>

**`StoreWindow`** · `src/frontend/features/store/StoreWindow.tsx:14-59` · function · ×0 files · ×0 uses

```tsx
export function StoreWindow({ tabs, initialTab, onClose }: { tabs: readonly StoreTab[]; initialTab?: string; onClose: () => void })
```
