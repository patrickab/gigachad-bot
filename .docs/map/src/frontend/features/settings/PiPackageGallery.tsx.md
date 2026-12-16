# `src/frontend/features/settings/PiPackageGallery.tsx`

?

## Directory

- [`src/frontend/features/settings/`](../settings.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/FloatingWindow.tsx`](../../components/ui/FloatingWindow.tsx.md)
- [`src/frontend/components/ui/Skeleton.tsx`](../../components/ui/Skeleton.tsx.md)
- [`src/frontend/components/ui/StyledSelect.tsx`](../../components/ui/StyledSelect.tsx.md)
- [`src/frontend/lib/backend/api/index.ts`](../../lib/backend/api/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/settings/LazySettings.ts`](LazySettings.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`GalleryPackage`](#interface-GalleryPackage) | interface | ×0 | ×0 | One search hit, the fields of npm's `/-/v1/search` the gallery shows. | `src/frontend/features/settings/PiPackageGallery.tsx:21-30` |
| [`PiPackageGallery`](#interface-PiPackageGallery) | function | ×0 | ×0 |  | `src/frontend/features/settings/PiPackageGallery.tsx:120-224` |
| [`searchPiPackages`](#interface-searchPiPackages) | function | ×0 | ×0 |  | `src/frontend/features/settings/PiPackageGallery.tsx:60-78` |
| [`webUrl`](#interface-webUrl) | function | ×0 | ×0 | A repository URL as npm writes it (`git+https://….git`, `git://`, `git@host:owner/repo`) as the page a browser opens. | `src/frontend/features/settings/PiPackageGallery.tsx:88-94` |

<a id="interface-GalleryPackage"></a>

**`GalleryPackage`** · `src/frontend/features/settings/PiPackageGallery.tsx:21-30` · interface · ×0 files · ×0 uses

```tsx
export interface GalleryPackage
```

One search hit, the fields of npm's `/-/v1/search` the gallery shows.

<a id="interface-PiPackageGallery"></a>

**`PiPackageGallery`** · `src/frontend/features/settings/PiPackageGallery.tsx:120-224` · function · ×0 files · ×0 uses

```tsx
export function PiPackageGallery({ onClose }: { onClose: () => void })
```

<a id="interface-searchPiPackages"></a>

**`searchPiPackages`** · `src/frontend/features/settings/PiPackageGallery.tsx:60-78` · function · ×0 files · ×0 uses

```tsx
export async function searchPiPackages(text: string, from: number, signal?: AbortSignal): Promise<{ total: number; packages: GalleryPackage[] }>
```

<a id="interface-webUrl"></a>

**`webUrl`** · `src/frontend/features/settings/PiPackageGallery.tsx:88-94` · function · ×0 files · ×0 uses

```tsx
export function webUrl(repository: string): string
```

A repository URL as npm writes it (`git+https://….git`, `git://`, `git@host:owner/repo`) as the page a browser opens.
