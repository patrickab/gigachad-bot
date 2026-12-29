# `src/frontend/features/store/piPackages.tsx`

The store's tab of Pi packages from npm, showing commands to try and install them.

Pi packages are npm packages with the `pi-package` keyword that extend the Pi coding agent. The tab installs nothing itself.

Consumes:
- The npm registry, asked straight from the browser, for the search and a package's `pi` manifest
- The backend's list of installed Pi packages, only for the installed marks

Provides:
- The tab definition with sorting by relevance, downloads or update date
- A function that turns an npm repository URL into a browser address

Facts:
- Installed marks are dropped when the backend fails or takes over 2 s, so browsing does not wait for it
- A total is reported only without a query, as npm's total for a text search counts loose matches
- The repository address is rewritten but its scheme is not checked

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
