# `src/frontend/lib/client/state/threadUsage.ts`

Usage readout (contract thread-view "Usage") as a shared resource: a thread's token sums.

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
| [`cacheHitRateOf`](#interface-cacheHitRateOf) | function | ×1 | ×1 | Share of the prompt tokens served from cache, null while there are none. | `src/frontend/lib/client/state/threadUsage.ts:14-17` |
| [`threadUsageResource`](#interface-threadUsageResource) | function | ×1 | ×1 |  | `src/frontend/lib/client/state/threadUsage.ts:9-11` |

<a id="interface-cacheHitRateOf"></a>

**`cacheHitRateOf`** · `src/frontend/lib/client/state/threadUsage.ts:14-17` · function · ×1 files · ×1 uses

```ts
export function cacheHitRateOf(usage: ThreadUsage): number | null
```

Share of the prompt tokens served from cache, null while there are none.

<a id="interface-threadUsageResource"></a>

**`threadUsageResource`** · `src/frontend/lib/client/state/threadUsage.ts:9-11` · function · ×1 files · ×1 uses

```ts
export function threadUsageResource(threadId: string): Resource<ThreadUsage>
```
