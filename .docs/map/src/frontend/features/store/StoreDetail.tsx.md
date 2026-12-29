# `src/frontend/features/store/StoreDetail.tsx`

Shared building blocks of the store's detail views, so all tabs look alike.

Consumes:
- A store entry's name, source, state and description

Provides:
- The entry header with facts, links, actions and status, and the titled sections, name chips and copyable command rows below
- The store's button and compact number format

Invariants:
- Texts come from outside, so they have to wrap, also a word without a break

Facts:
- Status sits above the description, so a long one does not push a question or error out of sight
- Link addresses are rendered as given: the caller decides which are safe
- The button defaults to `type="button"`: a form needs `type="submit"`

## Directory

- [`src/frontend/features/store/`](../store.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../components/ui/IconButton.tsx.md)
- [`src/frontend/features/store/defineStoreTab.ts`](defineStoreTab.ts.md)
- [`src/frontend/lib/copyText.ts`](../../lib/copyText.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)
- [`src/frontend/packages/chat-ui/src/useActionFeedback.ts`](../../packages/chat-ui/src/useActionFeedback.ts.md)

## Imported by

- [`src/frontend/features/store/AddConnector.tsx`](AddConnector.tsx.md)
- [`src/frontend/features/store/LibraryDetail.tsx`](LibraryDetail.tsx.md)
- [`src/frontend/features/store/StoreTabView.tsx`](StoreTabView.tsx.md)
- [`src/frontend/features/store/piPackages.tsx`](piPackages.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CopyRow`](#interface-CopyRow) | function | ×2 | ×4 |  | `src/frontend/features/store/StoreDetail.tsx:84-96` |
| [`StoreButton`](#interface-StoreButton) | function | ×2 | ×10 |  | `src/frontend/features/store/StoreDetail.tsx:71-82` |
| [`StoreChips`](#interface-StoreChips) | function | ×2 | ×3 |  | `src/frontend/features/store/StoreDetail.tsx:63-69` |
| [`StoreDetail`](#interface-StoreDetail) | function | ×2 | ×4 |  | `src/frontend/features/store/StoreDetail.tsx:18-52` |
| [`StoreSection`](#interface-StoreSection) | function | ×2 | ×18 |  | `src/frontend/features/store/StoreDetail.tsx:54-61` |
| [`compactNumber`](#interface-compactNumber) | function | ×2 | ×3 |  | `src/frontend/features/store/StoreDetail.tsx:14-16` |

<a id="interface-CopyRow"></a>

**`CopyRow`** · `src/frontend/features/store/StoreDetail.tsx:84-96` · function · ×2 files · ×4 uses

```tsx
export function CopyRow({ label, text, copyLabel }: { label: string; text: string; copyLabel: string })
```

<a id="interface-StoreButton"></a>

**`StoreButton`** · `src/frontend/features/store/StoreDetail.tsx:71-82` · function · ×2 files · ×10 uses

```tsx
export function StoreButton({ primary = false, type = "button", ...props }: { primary?: boolean } & Omit<ButtonHTMLAttributes<HTMLButtonElement>, "className">)
```

<a id="interface-StoreChips"></a>

**`StoreChips`** · `src/frontend/features/store/StoreDetail.tsx:63-69` · function · ×2 files · ×3 uses

```tsx
export function StoreChips({ names }: { names: readonly string[] })
```

<a id="interface-StoreDetail"></a>

**`StoreDetail`** · `src/frontend/features/store/StoreDetail.tsx:18-52` · function · ×2 files · ×4 uses

```tsx
export function StoreDetail({ entry, facts = [], links = [], actions, status, children }: {
  entry: StoreEntry
  facts?: readonly string[]
  links?: readonly { label: string; href: string }[]
  actions?: ReactNode
  status?: ReactNode
  children?: ReactNode
})
```

<a id="interface-StoreSection"></a>

**`StoreSection`** · `src/frontend/features/store/StoreDetail.tsx:54-61` · function · ×2 files · ×18 uses

```tsx
export function StoreSection({ title, children }: { title: string; children: ReactNode })
```

<a id="interface-compactNumber"></a>

**`compactNumber`** · `src/frontend/features/store/StoreDetail.tsx:14-16` · function · ×2 files · ×3 uses

```tsx
export function compactNumber(count: number): string
```
