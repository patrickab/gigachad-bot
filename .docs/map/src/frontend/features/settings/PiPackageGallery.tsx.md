# `src/frontend/features/settings/PiPackageGallery.tsx`

Window for browsing Pi extension packages on npm, seeing which are installed and copying the install command.

Opened from the settings menu by users with host access. It lists the npm packages that carry the `pi-package` keyword, the same set as pi.dev/packages. It installs nothing itself: the user copies a command to run in a terminal.

Consumes:
- The public npm registry, called straight from the browser: package search, and the `pi` manifest of a package's latest version
- The backend's list of packages in Pi's user settings, for the installed marks

Provides:
- Search, sorting and paging over the Pi packages, with a detail view naming the kinds of resources a package brings

Facts:
- Registry requests bypass the frontend's data layer and rely on npm answering cross-origin requests
- Sorting covers only the pages loaded so far, not the whole result
- The total is shown only without a search text, because npm's count for a text search includes loose matches
- A failed read of the installed packages is ignored on purpose: browsing works without the marks
- A failed "Load more" replaces the listed packages with the error

## Directory

- [`src/frontend/features/settings/`](../settings.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/FloatingWindow.tsx`](../../components/ui/FloatingWindow.tsx.md)
- [`src/frontend/components/ui/Skeleton.tsx`](../../components/ui/Skeleton.tsx.md)
- [`src/frontend/components/ui/StyledSelect.tsx`](../../components/ui/StyledSelect.tsx.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/settings/LazySettings.ts`](LazySettings.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`GalleryPackage`](#interface-GalleryPackage) | interface | ×0 | ×0 | One search hit, the fields of npm's `/-/v1/search` the gallery shows. | `src/frontend/features/settings/PiPackageGallery.tsx:22-31` |
| [`PiPackageGallery`](#interface-PiPackageGallery) | function | ×0 | ×0 |  | `src/frontend/features/settings/PiPackageGallery.tsx:121-225` |
| [`searchPiPackages`](#interface-searchPiPackages) | function | ×0 | ×0 |  | `src/frontend/features/settings/PiPackageGallery.tsx:61-79` |
| [`webUrl`](#interface-webUrl) | function | ×0 | ×0 | A repository URL as npm writes it (`git+https://….git`, `git://`, `git@host:owner/repo`) as the page a browser opens. | `src/frontend/features/settings/PiPackageGallery.tsx:89-95` |

<a id="interface-GalleryPackage"></a>

**`GalleryPackage`** · `src/frontend/features/settings/PiPackageGallery.tsx:22-31` · interface · ×0 files · ×0 uses

```tsx
export interface GalleryPackage
```

One search hit, the fields of npm's `/-/v1/search` the gallery shows.

<a id="interface-PiPackageGallery"></a>

**`PiPackageGallery`** · `src/frontend/features/settings/PiPackageGallery.tsx:121-225` · function · ×0 files · ×0 uses

```tsx
export function PiPackageGallery({ onClose }: { onClose: () => void })
```

<a id="interface-searchPiPackages"></a>

**`searchPiPackages`** · `src/frontend/features/settings/PiPackageGallery.tsx:61-79` · function · ×0 files · ×0 uses

```tsx
export async function searchPiPackages(text: string, from: number, signal?: AbortSignal): Promise<{ total: number; packages: GalleryPackage[] }>
```

<a id="interface-webUrl"></a>

**`webUrl`** · `src/frontend/features/settings/PiPackageGallery.tsx:89-95` · function · ×0 files · ×0 uses

```tsx
export function webUrl(repository: string): string
```

A repository URL as npm writes it (`git+https://….git`, `git://`, `git@host:owner/repo`) as the page a browser opens.
