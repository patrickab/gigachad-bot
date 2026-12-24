# `src/frontend/features/threads/threadUsage.ts`

Gives components an agent thread's token and cost totals, refreshed after each turn.

Consumes:
- The live thread, whose revision moves when it loads or a turn ends
- The thread's usage read from the backend

Provides:
- Usage totals and the cache hit rate, null until read

Facts:
- The first revision triggers no second read, because mounting already reads the usage
- Using this keeps the thread's live connection open while mounted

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
| [`useThreadUsage`](#interface-useThreadUsage) | function | ×1 | ×1 | The thread's token and cost sums, null until read (`error` says why when the read failed); holds the thread live while… | `src/frontend/features/threads/threadUsage.ts:8-22` |

<a id="interface-useThreadUsage"></a>

**`useThreadUsage`** · `src/frontend/features/threads/threadUsage.ts:8-22` · function · ×1 files · ×1 uses

```ts
export function useThreadUsage(
  threadId: string,
): { usage: ThreadUsage | null; cacheHitRate: number | null; error: string | null }
```

The thread's token and cost sums, null until read (`error` says why when the read failed); holds the thread live while mounted.
