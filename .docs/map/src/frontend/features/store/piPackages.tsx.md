# `src/frontend/features/store/piPackages.tsx`

The store's tab of Pi packages: npm packages with the `pi-package` keyword, with the commands to try and install one.…

## Directory

- [`src/frontend/features/store/`](../store.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/Skeleton.tsx`](../../components/ui/Skeleton.tsx.md)
- [`src/frontend/features/store/StoreDetail.tsx`](StoreDetail.tsx.md)
- [`src/frontend/features/store/defineStoreTab.ts`](defineStoreTab.ts.md)
- [`src/frontend/hooks/useLoaded.ts`](../../hooks/useLoaded.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/store/storeTabs.ts`](storeTabs.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PI_PACKAGES_TAB`](#interface-PI_PACKAGES_TAB) | constant | ×1 | ×1 |  | `src/frontend/features/store/piPackages.tsx:131-142` |
| [`webUrl`](#interface-webUrl) | function | ×0 | ×0 | The browser page of a repository URL as npm writes it: `git+https://….git`, `git://`, `git@host:owner/repo`. | `src/frontend/features/store/piPackages.tsx:95-101` |

<a id="interface-PI_PACKAGES_TAB"></a>

**`PI_PACKAGES_TAB`** · `src/frontend/features/store/piPackages.tsx:131-142` · constant · ×1 files · ×1 uses

```tsx
export const PI_PACKAGES_TAB
```

<a id="interface-webUrl"></a>

**`webUrl`** · `src/frontend/features/store/piPackages.tsx:95-101` · function · ×0 files · ×0 uses

```tsx
export function webUrl(repository: string): string
```

The browser page of a repository URL as npm writes it: `git+https://….git`, `git://`, `git@host:owner/repo`.
