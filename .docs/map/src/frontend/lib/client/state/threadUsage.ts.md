# `src/frontend/lib/client/state/threadUsage.ts`

Shares an agent thread's token and cost sums between views and adds each ended turn to them.

Consumes:
- The thread usage route, which is expensive: the Pi service behind the backend builds the whole conversation for it
- The result carried by a thread's turn-ended event, passed in by the live thread

Provides:
- One shared usage value per thread
- Ended turns counted once in the sums without a request
- The share of prompt tokens served from cache

Invariants:
- The sums equal what the backend answers: only a completed turn with a usage counts, and the cost is null only while no turn reported one
- A turn is added only to sums whose latest read answered; otherwise the sums are read again

State:
- Module-level sets of threads whose latest read has not answered, and of threads that reconnected and counted no turn since

Facts:
- The first counted turn after a reconnect rereads the sums: it may be a replayed event of a turn they already hold
- Without sums read yet an ended turn makes nothing up; it only outdates a read under way
- Prompt tokens are the sum of input, cache-read and cache-write tokens; the rate is null while that is zero

## Directory

- [`src/frontend/lib/client/state/`](../state.md)

## Imports

- [`src/frontend/lib/client/api/index.ts`](../api/index.ts.md)
- [`src/frontend/lib/client/state/resource.ts`](resource.ts.md)
- [`src/frontend/lib/client/state/threadTypes.ts`](threadTypes.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md)

## Imported by

- [`src/frontend/lib/client/index.ts`](../index.ts.md)
- [`src/frontend/lib/client/state/liveThread.ts`](liveThread.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`threadUsageResource`](#interface-threadUsageResource) | function | ×2 | ×2 |  | `src/frontend/lib/client/state/threadUsage.ts:25-27` |
| [`cacheHitRateOf`](#interface-cacheHitRateOf) | function | ×1 | ×1 | Share of the prompt tokens served from cache, null while there are none. | `src/frontend/lib/client/state/threadUsage.ts:57-60` |
| [`countEndedTurn`](#interface-countEndedTurn) | function | ×1 | ×1 | Count a turn that just ended in the thread's sums; without sums read yet nothing is made up. | `src/frontend/lib/client/state/threadUsage.ts:46-54` |
| [`markUsageReconnected`](#interface-markUsageReconnected) | function | ×1 | ×1 | The thread's events resume after a gap: its next ended turn may be one the sums already hold. | `src/frontend/lib/client/state/threadUsage.ts:41-43` |

<a id="interface-threadUsageResource"></a>

**`threadUsageResource`** · `src/frontend/lib/client/state/threadUsage.ts:25-27` · function · ×2 files · ×2 uses

```ts
export function threadUsageResource(threadId: string): Resource<ThreadUsage>
```

<a id="interface-cacheHitRateOf"></a>

**`cacheHitRateOf`** · `src/frontend/lib/client/state/threadUsage.ts:57-60` · function · ×1 files · ×1 uses

```ts
export function cacheHitRateOf(usage: ThreadUsage): number | null
```

Share of the prompt tokens served from cache, null while there are none.

<a id="interface-countEndedTurn"></a>

**`countEndedTurn`** · `src/frontend/lib/client/state/threadUsage.ts:46-54` · function · ×1 files · ×1 uses

```ts
export function countEndedTurn(threadId: string, result: TurnResult): void
```

Count a turn that just ended in the thread's sums; without sums read yet nothing is made up.

<a id="interface-markUsageReconnected"></a>

**`markUsageReconnected`** · `src/frontend/lib/client/state/threadUsage.ts:41-43` · function · ×1 files · ×1 uses

```ts
export function markUsageReconnected(threadId: string): void
```

The thread's events resume after a gap: its next ended turn may be one the sums already hold.
