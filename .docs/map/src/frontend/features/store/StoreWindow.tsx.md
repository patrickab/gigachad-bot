# `src/frontend/features/store/StoreWindow.tsx`

The store: one window for everything that can be browsed and installed, each kind in a tab (contract store-window).

## Directory

- [`src/frontend/features/store/`](../store.md)

## Imports

- [`src/frontend/components/ui/ErrorBoundary.tsx`](../../components/ui/ErrorBoundary.tsx.md)
- [`src/frontend/components/ui/FloatingWindow.tsx`](../../components/ui/FloatingWindow.tsx.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../components/ui/IconButton.tsx.md)
- [`src/frontend/components/ui/PillTabs.tsx`](../../components/ui/PillTabs.tsx.md)
- [`src/frontend/features/store/StoreTabView.tsx`](StoreTabView.tsx.md)
- [`src/frontend/features/store/defineStoreTab.ts`](defineStoreTab.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/settings/LazySettings.ts`](../settings/LazySettings.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`StoreWindow`](#interface-StoreWindow) | function | ×0 | ×0 |  | `src/frontend/features/store/StoreWindow.tsx:17-65` |

<a id="interface-StoreWindow"></a>

**`StoreWindow`** · `src/frontend/features/store/StoreWindow.tsx:17-65` · function · ×0 files · ×0 uses

```tsx
export function StoreWindow({ tabs, initialTab, onClose }: { tabs: readonly StoreTab[]; initialTab?: string; onClose: () => void })
```
