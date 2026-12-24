# `src/frontend/features/threads/threadUsage.ts`

Gives components an agent thread's token and cost totals, kept current while the thread is shown.

Consumes:
- The thread's shared usage sums, which the live thread keeps current

Provides:
- Usage totals and the cache hit rate, null until read

Facts:
- Every mount reads the usage from the backend again
- Using this keeps the thread's live connection open while mounted; that hold is what makes ended turns join the sums
- It does not subscribe to the live state, so streamed text causes no render; an ended turn does, through the sums

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/hooks/useResource.ts`](../../hooks/useResource.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/pi/PiTopBar.tsx`](../pi/PiTopBar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useThreadUsage`](#interface-useThreadUsage) | function | ×1 | ×1 | The thread's token and cost sums, null until read (`error` says why when the read failed); holds the thread live while… | `src/frontend/features/threads/threadUsage.ts:8-17` |

<a id="interface-useThreadUsage"></a>

**`useThreadUsage`** · `src/frontend/features/threads/threadUsage.ts:8-17` · function · ×1 files · ×1 uses

```ts
export function useThreadUsage(
  threadId: string,
): { usage: ThreadUsage | null; cacheHitRate: number | null; error: string | null }
```

The thread's token and cost sums, null until read (`error` says why when the read failed); holds the thread live while mounted.
