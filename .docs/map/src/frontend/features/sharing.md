# `src/frontend/features/sharing`

Public share links: the panel that creates or revokes a resource's link, and the lookup of what a link opens.

A share link carries a secret, which the page behind the link hands to the backend in exchange for the shared resource. The backend keeps only a hash of that secret, so a link's address can be shown only right after it was created; for an existing link the panel offers a replacement. The desktop app offers the panel in the top bar of a canvas stored in the app. A lookup the backend answers with 404 counts as a link that does not work; any other failure is reported as a failed load.

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                                      | Description |
| --------------------------------------------------------- | --- |
| [`ShareButton.tsx`](sharing/ShareButton.tsx.md)           | The share button and panel for one resource: create, copy, replace or revoke its public link. |
| [`useSharedResource.ts`](sharing/useSharedResource.ts.md) | Loads what a share link points to, telling a dead link apart from a failed load. |

## Imports from

- [`src/frontend/components/ui/`](../components/ui.md)
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/`](../lib/client.md)

## Imported by

- [`src/frontend/app/_components/`](../app/_components.md)
- [`src/frontend/app/share/`](../app/share.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ShareButton`](sharing/ShareButton.tsx.md#interface-ShareButton) | function | ×1 | ×1 | Opens the share panel of one resource: create, copy, replace or revoke its link. `className` matches the trigger to its… | `src/frontend/features/sharing/ShareButton.tsx:20-26` |
| [`useSharedResource`](sharing/useSharedResource.ts.md#interface-useSharedResource) | function | ×1 | ×1 | `resource` is undefined while loading or after a failed load, null for a link that opens nothing. | `src/frontend/features/sharing/useSharedResource.ts:9-13` |

**`ShareButton`** · `src/frontend/features/sharing/ShareButton.tsx:20-26` · function · ×1 files · ×1 uses

```tsx
export function ShareButton({ target, className }: { target: ShareTarget; className?: string })
```

Opens the share panel of one resource: create, copy, replace or revoke its link. `className` matches the trigger to its neighbors.

**`useSharedResource`** · `src/frontend/features/sharing/useSharedResource.ts:9-13` · function · ×1 files · ×1 uses

```ts
export function useSharedResource(secret: string): { resource: SharedResource | null | undefined; hasFailed: boolean }
```

`resource` is undefined while loading or after a failed load, null for a link that opens nothing.
