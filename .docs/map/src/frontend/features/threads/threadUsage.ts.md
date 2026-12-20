# `src/frontend/features/threads/threadUsage.ts`

React bindings of the usage readouts (`@/lib/client`'s `state/threadUsage.ts`): a thread's token sums, every harness's…

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/features/threads/useResource.ts`](useResource.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/pi/PiTopBar.tsx`](../pi/PiTopBar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useThreadUsage`](#interface-useThreadUsage) | function | ×1 | ×1 | The thread's token and cost sums, null until read (`error` says why when the read failed); holds the thread live while… | `src/frontend/features/threads/threadUsage.ts:10-24` |
| [`useHarnessUsage`](#interface-useHarnessUsage) | function | ×0 | ×0 | Quota meters per harness that declares usage, empty until read. | `src/frontend/features/threads/threadUsage.ts:27-29` |

<a id="interface-useThreadUsage"></a>

**`useThreadUsage`** · `src/frontend/features/threads/threadUsage.ts:10-24` · function · ×1 files · ×1 uses

```ts
export function useThreadUsage(
  threadId: string,
): { usage: ThreadUsage | null; cacheHitRate: number | null; error: string | null }
```

The thread's token and cost sums, null until read (`error` says why when the read failed); holds the thread live while mounted.

<a id="interface-useHarnessUsage"></a>

**`useHarnessUsage`** · `src/frontend/features/threads/threadUsage.ts:27-29` · function · ×0 files · ×0 uses

```ts
export function useHarnessUsage(): HarnessUsage[]
```

Quota meters per harness that declares usage, empty until read.
