# `src/frontend/features/sharing/useSharedResource.ts`

What a share link opens: undefined while loading, null for an unknown, rotated or revoked link.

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
