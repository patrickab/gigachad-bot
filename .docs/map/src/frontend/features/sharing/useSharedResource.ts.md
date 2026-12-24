# `src/frontend/features/sharing/useSharedResource.ts`

Loads what a share link points to, or reports that the link does not work.

Consumes:
- The secret from the share link, which the backend exchanges for the shared resource

Provides:
- Three outcomes: undefined while loading, null for a link that does not work, else the resource

Facts:
- Every failed read counts as a dead link, a network failure included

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
| [`useSharedResource`](#interface-useSharedResource) | function | ×1 | ×1 | What a share link opens: undefined while loading, null for an unknown, rotated or revoked link. | `src/frontend/features/sharing/useSharedResource.ts:8-11` |

<a id="interface-useSharedResource"></a>

**`useSharedResource`** · `src/frontend/features/sharing/useSharedResource.ts:8-11` · function · ×1 files · ×1 uses

```ts
export function useSharedResource(secret: string): SharedResource | null | undefined
```

What a share link opens: undefined while loading, null for an unknown, rotated or revoked link.
