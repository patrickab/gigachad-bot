# `src/frontend/features/sharing/useSharedResource.ts`

Loads what a share link points to, telling a dead link apart from a failed load.

Consumes:
- The secret from the share link, which the backend exchanges for the shared resource
- The backend's 404 as the answer for an unknown, rotated or revoked link

Provides:
- The resource, undefined while loading, null after a 404, and a failure flag for any other error

Facts:
- It has no retry of its own: the caller remounts to read the link again

## Directory

- [`src/frontend/features/sharing/`](../sharing.md)

## Imports

- [`src/frontend/hooks/useLoaded.ts`](../../hooks/useLoaded.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/app/share/page.tsx`](../../app/share/page.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useSharedResource`](#interface-useSharedResource) | function | ×1 | ×1 | `resource` is undefined while loading or after a failed load, null for an unknown or revoked link. | `src/frontend/features/sharing/useSharedResource.ts:8-12` |

<a id="interface-useSharedResource"></a>

**`useSharedResource`** · `src/frontend/features/sharing/useSharedResource.ts:8-12` · function · ×1 files · ×1 uses

```ts
export function useSharedResource(secret: string): { resource: SharedResource | null | undefined; hasFailed: boolean }
```

`resource` is undefined while loading or after a failed load, null for an unknown or revoked link.
