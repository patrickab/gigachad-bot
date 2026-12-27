# `src/frontend/features/sharing/ShareButton.tsx`

The share button and panel for one resource: create, copy, replace or revoke its public link.

Consumes:
- The backend's share routes: whether a link exists and what access it gives, creating one, revoking it

Provides:
- A new link is copied to the clipboard as soon as it is created
- The copy button shows whether the last copy succeeded

Facts:
- A link's address can be shown only right after creating it, since the backend keeps just a hash of the secret; for an existing link the panel offers a new one instead
- A failed copy shows for a moment with the advice to select the link, which stays selectable in the panel

## Directory

- [`src/frontend/features/sharing/`](../sharing.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../components/ui/IconButton.tsx.md)
- [`src/frontend/components/ui/MenuPopover.tsx`](../../components/ui/MenuPopover.tsx.md)
- [`src/frontend/hooks/useLoadWhile.ts`](../../hooks/useLoadWhile.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ShareButton`](#interface-ShareButton) | function | ×1 | ×1 | Opens the share panel of one resource: create, copy, replace or revoke its link. `className` matches the trigger to its… | `src/frontend/features/sharing/ShareButton.tsx:20-26` |

<a id="interface-ShareButton"></a>

**`ShareButton`** · `src/frontend/features/sharing/ShareButton.tsx:20-26` · function · ×1 files · ×1 uses

```tsx
export function ShareButton({ target, className }: { target: ShareTarget; className?: string })
```

Opens the share panel of one resource: create, copy, replace or revoke its link. `className` matches the trigger to its neighbors.
