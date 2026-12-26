# `src/frontend/features/store/StoreDetail.tsx`

Shared parts of a store tab's `Detail`, so all tabs look alike: the entry's header, the titled parts below it, and what…

## Directory

- [`src/frontend/features/store/`](../store.md)

## Imports

- [`src/frontend/components/ui/IconButton.tsx`](../../components/ui/IconButton.tsx.md)
- [`src/frontend/features/store/defineStoreTab.ts`](defineStoreTab.ts.md)
- [`src/frontend/lib/copyText.ts`](../../lib/copyText.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/store/AddConnector.tsx`](AddConnector.tsx.md)
- [`src/frontend/features/store/LibraryDetail.tsx`](LibraryDetail.tsx.md)
- [`src/frontend/features/store/StoreTabView.tsx`](StoreTabView.tsx.md)
- [`src/frontend/features/store/piPackages.tsx`](piPackages.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CopyRow`](#interface-CopyRow) | function | ×2 | ×4 | A line of code to copy, with what it is before it; `copyLabel` names the copy button. | `src/frontend/features/store/StoreDetail.tsx:102-121` |
| [`StoreButton`](#interface-StoreButton) | function | ×2 | ×10 | A button of the store; `primary` for the one that installs. | `src/frontend/features/store/StoreDetail.tsx:88-99` |
| [`StoreChips`](#interface-StoreChips) | function | ×2 | ×3 | Short names side by side, e.g. what a package brings. | `src/frontend/features/store/StoreDetail.tsx:79-85` |
| [`StoreDetail`](#interface-StoreDetail) | function | ×2 | ×4 | The right side of the store window: header with the entry's name, state, source, description and links, then the body. | `src/frontend/features/store/StoreDetail.tsx:33-66` |
| [`StoreSection`](#interface-StoreSection) | function | ×2 | ×18 | A titled part of a detail's body. | `src/frontend/features/store/StoreDetail.tsx:69-76` |
| [`compactNumber`](#interface-compactNumber) | function | ×2 | ×3 | A count in short form, e.g. `12K`. | `src/frontend/features/store/StoreDetail.tsx:15-17` |

<a id="interface-CopyRow"></a>

**`CopyRow`** · `src/frontend/features/store/StoreDetail.tsx:102-121` · function · ×2 files · ×4 uses

```tsx
export function CopyRow({ label, text, copyLabel }: { label: string; text: string; copyLabel: string })
```

A line of code to copy, with what it is before it; `copyLabel` names the copy button.

<a id="interface-StoreButton"></a>

**`StoreButton`** · `src/frontend/features/store/StoreDetail.tsx:88-99` · function · ×2 files · ×10 uses

```tsx
export function StoreButton({ primary = false, type = "button", ...props }: { primary?: boolean } & Omit<ButtonHTMLAttributes<HTMLButtonElement>, "className">)
```

A button of the store; `primary` for the one that installs.

<a id="interface-StoreChips"></a>

**`StoreChips`** · `src/frontend/features/store/StoreDetail.tsx:79-85` · function · ×2 files · ×3 uses

```tsx
export function StoreChips({ names }: { names: readonly string[] })
```

Short names side by side, e.g. what a package brings.

<a id="interface-StoreDetail"></a>

**`StoreDetail`** · `src/frontend/features/store/StoreDetail.tsx:33-66` · function · ×2 files · ×4 uses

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

The right side of the store window: header with the entry's name, state, source, description and links, then the body.

Attributes
----------
facts : readonly string[] | undefined
    Short facts after the source, e.g. version and date.
links : readonly { label: string; href: string }[] | undefined
    Pages about the entry, opened in the browser.
actions : ReactNode | undefined
    Buttons at the header's right, e.g. install and remove.
status : ReactNode | undefined
    What the actions have to say, e.g. a question or an error. Close below them, as a long description would push it out of sight.

<a id="interface-StoreSection"></a>

**`StoreSection`** · `src/frontend/features/store/StoreDetail.tsx:69-76` · function · ×2 files · ×18 uses

```tsx
export function StoreSection({ title, children }: { title: string; children: ReactNode })
```

A titled part of a detail's body.

<a id="interface-compactNumber"></a>

**`compactNumber`** · `src/frontend/features/store/StoreDetail.tsx:15-17` · function · ×2 files · ×3 uses

```tsx
export function compactNumber(count: number): string
```

A count in short form, e.g. `12K`.
