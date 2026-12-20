# `src/frontend/features/settings/PiPackageGallery.tsx`

Pi package gallery of npm packages, see below; registry requests go to npm directly, outside the data layer.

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
