# `src/frontend/features/store/LibraryDetail.tsx`

The store's detail view of an agent, skill or connector, with install, update and remove.

It shows what the item is and brings: its sign-ins, skills, connectors, connection and the settings that have no effect here, plus how to use it once installed.

Consumes:
- The shared detail resource and running actions of library items
- The sign-in control, for the logins an item needs
- The store's shared detail parts

Provides:
- The detail view of the Agents, Skills and Connectors tabs
- The conversion of a backend store item into a store list entry, and the id of the user's own catalogue

Invariants:
- Install and update stay disabled until the detail is read, and are hidden when reading failed
- An installed item can be removed even when reading its detail failed
- Only http and https addresses from outside become links

Facts:
- The user's own agents get no actions; the view points to the folder they live in
- Trying again remounts the view, which reads anew
- A change of a sign-in renews the composer's agents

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
| [`LibraryDetail`](#interface-LibraryDetail) | function | ×1 | ×1 |  | `src/frontend/features/store/LibraryDetail.tsx:45-49` |
| [`LibraryEntry`](#interface-LibraryEntry) | interface | ×1 | ×3 |  | `src/frontend/features/store/LibraryDetail.tsx:23-25` |
| [`OWN_CATALOGUE`](#interface-OWN_CATALOGUE) | constant | ×1 | ×1 |  | `src/frontend/features/store/LibraryDetail.tsx:16` |
| [`toLibraryEntry`](#interface-toLibraryEntry) | function | ×1 | ×1 |  | `src/frontend/features/store/LibraryDetail.tsx:27-37` |

<a id="interface-LibraryDetail"></a>

**`LibraryDetail`** · `src/frontend/features/store/LibraryDetail.tsx:45-49` · function · ×1 files · ×1 uses

```tsx
export function LibraryDetail({ entry, onChanged }: { entry: LibraryEntry; onChanged: () => void })
```

<a id="interface-LibraryEntry"></a>

**`LibraryEntry`** · `src/frontend/features/store/LibraryDetail.tsx:23-25` · interface · ×1 files · ×3 uses

```tsx
export interface LibraryEntry extends StoreEntry
```

<a id="interface-OWN_CATALOGUE"></a>

**`OWN_CATALOGUE`** · `src/frontend/features/store/LibraryDetail.tsx:16` · constant · ×1 files · ×1 uses

```tsx
export const OWN_CATALOGUE
```

<a id="interface-toLibraryEntry"></a>

**`toLibraryEntry`** · `src/frontend/features/store/LibraryDetail.tsx:27-37` · function · ×1 files · ×1 uses

```tsx
export function toLibraryEntry(item: StoreItem): LibraryEntry
```
