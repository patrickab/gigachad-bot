# `src/frontend/features/store/AddConnector.tsx`

Lets the user install a connector, an MCP server, by typing its address in the store.

Consumes:
- The library's add-connector call, with an address and optional name
- The store's shared button

Provides:
- The control of the Connectors tab; after an install it clears the fields, closes and calls `onChanged`

State:
- The typed address and name, held outside the popover

Facts:
- A press outside closes the popover, which therefore must not own the input or the running install
- An address with a query string draws a warning that the part is stored in plain text

## Directory

- [`src/frontend/features/store/`](../store.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/PillPopover.tsx`](../../components/ui/PillPopover.tsx.md)
- [`src/frontend/features/store/StoreDetail.tsx`](StoreDetail.tsx.md)
- [`src/frontend/features/store/libraryItems.ts`](libraryItems.ts.md)
- [`src/frontend/hooks/useAsyncAction.ts`](../../hooks/useAsyncAction.ts.md)

## Imported by

- [`src/frontend/features/store/libraryTabs.tsx`](libraryTabs.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AddConnector`](#interface-AddConnector) | function | ×1 | ×1 |  | `src/frontend/features/store/AddConnector.tsx:14-56` |

<a id="interface-AddConnector"></a>

**`AddConnector`** · `src/frontend/features/store/AddConnector.tsx:14-56` · function · ×1 files · ×1 uses

```tsx
export function AddConnector({ onChanged }: { onChanged: () => void })
```
