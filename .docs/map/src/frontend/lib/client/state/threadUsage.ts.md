# `src/frontend/lib/client/state/threadUsage.ts`

Shares an agent thread's token usage between views and works out its cache hit rate.

Consumes:
- The thread usage route

Provides:
- One shared usage value per thread
- The share of prompt tokens served from cache

Facts:
- Nothing here refreshes the value: the React binding reads it again when the live thread loads or a turn ends
- Prompt tokens are the sum of input, cache-read and cache-write tokens; the rate is null while that is zero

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
