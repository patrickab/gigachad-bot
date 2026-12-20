# `src/frontend/features/sharing`

?

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                                      | Description |
| --------------------------------------------------------- | --- |
| [`ShareButton.tsx`](sharing/ShareButton.tsx.md)           | The share panel of one resource: create, copy, replace or revoke its link. |
| [`useSharedResource.ts`](sharing/useSharedResource.ts.md) | What a share link opens: undefined while loading, null for an unknown, rotated or revoked link. |

## Imports from

- [`src/frontend/components/ui/`](../components/ui.md)
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/`](../lib/client.md)

## Imported by

- [`src/frontend/app/share/`](../app/share.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useSharedResource`](sharing/useSharedResource.ts.md#interface-useSharedResource) | function | ×1 | ×1 | What a share link opens: undefined while loading, null for an unknown, rotated or revoked link. | `src/frontend/features/sharing/useSharedResource.ts:8-11` |

**`useSharedResource`** · `src/frontend/features/sharing/useSharedResource.ts:8-11` · function · ×1 files · ×1 uses

```ts
export function useSharedResource(secret: string): SharedResource | null | undefined
```

What a share link opens: undefined while loading, null for an unknown, rotated or revoked link.
