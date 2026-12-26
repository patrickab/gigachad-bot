# `src/frontend/features/store/LibraryDetail.tsx`

The right side of the store for an agent, a skill or a connector: what it is and brings, and installing, updating and…

## Directory

- [`src/frontend/features/store/`](../store.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/InlineConfirm.tsx`](../../components/ui/InlineConfirm.tsx.md)
- [`src/frontend/components/ui/StatusDot.tsx`](../../components/ui/StatusDot.tsx.md)
- [`src/frontend/features/sign-in/SignInControl.tsx`](../sign-in/SignInControl.tsx.md)
- [`src/frontend/features/store/StoreDetail.tsx`](StoreDetail.tsx.md)
- [`src/frontend/features/store/defineStoreTab.ts`](defineStoreTab.ts.md)
- [`src/frontend/features/store/libraryItems.ts`](libraryItems.ts.md)
- [`src/frontend/hooks/useResource.ts`](../../hooks/useResource.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/store/libraryTabs.tsx`](libraryTabs.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LibraryDetail`](#interface-LibraryDetail) | function | ×1 | ×1 |  | `src/frontend/features/store/LibraryDetail.tsx:47-51` |
| [`LibraryEntry`](#interface-LibraryEntry) | interface | ×1 | ×3 |  | `src/frontend/features/store/LibraryDetail.tsx:25-27` |
| [`OWN_CATALOGUE`](#interface-OWN_CATALOGUE) | constant | ×1 | ×1 | The catalogue of the owner's own agents. | `src/frontend/features/store/LibraryDetail.tsx:19` |
| [`toLibraryEntry`](#interface-toLibraryEntry) | function | ×1 | ×1 |  | `src/frontend/features/store/LibraryDetail.tsx:29-39` |

<a id="interface-LibraryDetail"></a>

**`LibraryDetail`** · `src/frontend/features/store/LibraryDetail.tsx:47-51` · function · ×1 files · ×1 uses

```tsx
export function LibraryDetail({ entry, onChanged }: { entry: LibraryEntry; onChanged: () => void })
```

<a id="interface-LibraryEntry"></a>

**`LibraryEntry`** · `src/frontend/features/store/LibraryDetail.tsx:25-27` · interface · ×1 files · ×3 uses

```tsx
export interface LibraryEntry extends StoreEntry
```

<a id="interface-OWN_CATALOGUE"></a>

**`OWN_CATALOGUE`** · `src/frontend/features/store/LibraryDetail.tsx:19` · constant · ×1 files · ×1 uses

```tsx
export const OWN_CATALOGUE
```

The catalogue of the owner's own agents.

<a id="interface-toLibraryEntry"></a>

**`toLibraryEntry`** · `src/frontend/features/store/LibraryDetail.tsx:29-39` · function · ×1 files · ×1 uses

```tsx
export function toLibraryEntry(item: StoreItem): LibraryEntry
```
