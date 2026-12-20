# `src/frontend/features/sharing/ShareButton.tsx`

The share panel of one resource: create, copy, replace or revoke its link.

## Directory

- [`src/frontend/features/sharing/`](../sharing.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../components/ui/IconButton.tsx.md)
- [`src/frontend/components/ui/MenuPopover.tsx`](../../components/ui/MenuPopover.tsx.md)
- [`src/frontend/hooks/useLoadWhile.ts`](../../hooks/useLoadWhile.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ShareButton`](#interface-ShareButton) | function | ×0 | ×0 | Opens the share panel of one resource: create, copy, replace or revoke its link. `className` matches the trigger to its… | `src/frontend/features/sharing/ShareButton.tsx:20-26` |

<a id="interface-ShareButton"></a>

**`ShareButton`** · `src/frontend/features/sharing/ShareButton.tsx:20-26` · function · ×0 files · ×0 uses

```tsx
export function ShareButton({ target, className }: { target: ShareTarget; className?: string })
```

Opens the share panel of one resource: create, copy, replace or revoke its link. `className` matches the trigger to its neighbors.
