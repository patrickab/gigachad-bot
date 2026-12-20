# `src/frontend/lib/client/state/threadUsage.ts`

Usage readouts (contract thread-view "Usage") as shared resources: a thread's token sums and every harness's quota…

## Directory

- [`src/frontend/lib/client/state/`](../state.md)

## Imports

- [`src/frontend/lib/client/api/index.ts`](../api/index.ts.md)
- [`src/frontend/lib/client/state/resource.ts`](resource.ts.md)
- [`src/frontend/lib/client/state/threadTypes.ts`](threadTypes.ts.md)

## Imported by

- [`src/frontend/lib/client/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`cacheHitRateOf`](#interface-cacheHitRateOf) | function | ×1 | ×1 | Share of the prompt tokens served from cache, null while there are none. | `src/frontend/lib/client/state/threadUsage.ts:17-20` |
| [`harnessUsageResource`](#interface-harnessUsageResource) | constant | ×1 | ×1 |  | `src/frontend/lib/client/state/threadUsage.ts:10` |
| [`threadUsageResource`](#interface-threadUsageResource) | function | ×1 | ×1 |  | `src/frontend/lib/client/state/threadUsage.ts:12-14` |

<a id="interface-cacheHitRateOf"></a>

**`cacheHitRateOf`** · `src/frontend/lib/client/state/threadUsage.ts:17-20` · function · ×1 files · ×1 uses

```ts
export function cacheHitRateOf(usage: ThreadUsage): number | null
```

Share of the prompt tokens served from cache, null while there are none.

<a id="interface-harnessUsageResource"></a>

**`harnessUsageResource`** · `src/frontend/lib/client/state/threadUsage.ts:10` · constant · ×1 files · ×1 uses

```ts
export const harnessUsageResource
```

<a id="interface-threadUsageResource"></a>

**`threadUsageResource`** · `src/frontend/lib/client/state/threadUsage.ts:12-14` · function · ×1 files · ×1 uses

```ts
export function threadUsageResource(threadId: string): Resource<ThreadUsage>
```
