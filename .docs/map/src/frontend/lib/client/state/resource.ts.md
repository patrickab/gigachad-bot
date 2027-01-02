# `src/frontend/lib/client/state/resource.ts`

The shared cache for a value read from the backend, so many views share one copy and one request.

Lists, settings and catalogues are each one such resource. A view subscribes to it, a change invalidates it, and every subscriber sees the newly read value. It also offers a time-limited, repeated load for callers that must get a value at startup.

Consumes:
- One read function per value, which gets an abort signal
- The connection pool, which a hanging request leaves

Provides:
- At most one read in progress per value, however many callers load or invalidate it
- A request unanswered for 15 s is sent again over a fresh connection; the timer does this once, a later invalidation or forced re-read of a hung one again
- A forced re-read that also reads a value never loaded and leaves a running read alone unless it hangs
- Families of resources by key, a re-read that can be awaited, and a retry of failed first loads and re-reads
- A load that fails an attempt after 15 s and repeats every failed attempt 2 s later for as long as the caller says
- A reset of every value between tests, which modules keeping state beside a resource can join

Invariants:
- An answer whose request began in an earlier task than the latest invalidation or direct write never becomes the value
- One caller's abort does not cancel the read for the others
- The hang timer does not replace a replacement, so a slow but healthy backend can still answer

State:
- Module-level sets of pending retries and reset functions; each resource holds its value and running read

Facts:
- A read that takes longer than 15 s is therefore sent twice; a read function that ignores the signal keeps the first request running
- A resource that turns off the retry of a failed first load is also not read again by an invalidation after that failure: it counts as never loaded
- Invalidating a value nobody subscribes to forgets it; a subscribed one that nobody tried to load stays unread, one whose first load failed is read again unless its retry is turned off
- A running request is awaited and followed by one more instead of being aborted, because the backend's list routes run to their end anyway; only a request older than 15 s is aborted as hung
- An invalidation in the same task a request began in does not restart it
- `revalidateStale` repeats, for subscribed values, a failed first load (unless turned off) and a failed re-read that an invalidation started; the old value stays meanwhile
- The repeated load aborts an attempt's signal when the attempt ends, also after success, so the other parts of a joint load end with one that failed
- A family never drops a member, so invalidating all members covers every key ever used
- An equality test, given to one resource or to a whole family, keeps the old object when the answer is the same, so nothing re-renders; without one every re-read notifies all subscribers
- With an equality test a successful but equal re-read notifies nobody, so a subscriber cannot use notifications to learn that a read succeeded

## Directory

- [`src/frontend/lib/client/state/`](../state.md)

## Imports

- [`src/frontend/lib/client/http/connectionPool.ts`](../http/connectionPool.ts.md)

## Imported by

- [`src/frontend/lib/client/index.ts`](../index.ts.md)
- [`src/frontend/lib/client/state/documentChanges.ts`](documentChanges.ts.md)
- [`src/frontend/lib/client/state/factoryReads.ts`](factoryReads.ts.md)
- [`src/frontend/lib/client/state/liveThread.ts`](liveThread.ts.md)
- [`src/frontend/lib/client/state/resources.ts`](resources.ts.md)
- [`src/frontend/lib/client/state/sessionRows.ts`](sessionRows.ts.md)
- [`src/frontend/lib/client/state/threadLists.ts`](threadLists.ts.md)
- [`src/frontend/lib/client/state/threadUsage.ts`](threadUsage.ts.md)
- [`src/frontend/lib/client/state/threadWorkspace.ts`](threadWorkspace.ts.md)
- [`src/frontend/vitest.setup.ts`](../../../vitest.setup.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`refresh`](#interface-refresh) | function | ×9 | ×11 | Invalidate `resource` and wait for the re-read of a held, subscribed value. A failed read keeps the value and rejects… | `src/frontend/lib/client/state/resource.ts:227-231` |
| [`createResource`](#interface-createResource) | function | ×7 | ×26 | Share `read`'s result between every caller and subscriber. | `src/frontend/lib/client/state/resource.ts:59-200` |
| [`resourceFamily`](#interface-resourceFamily) | function | ×7 | ×14 | Share `read`'s result per key, e.g. the reasoning levels of each model. | `src/frontend/lib/client/state/resource.ts:210-224` |
| [`Resource`](#interface-Resource) | interface | ×6 | ×16 | One backend value shared by every subscriber. | `src/frontend/lib/client/state/resource.ts:6-22` |
| [`onResourcesReset`](#interface-onResourcesReset) | function | ×4 | ×4 | Run `forget` with every `resetResources`, for state kept beside a resource. | `src/frontend/lib/client/state/resource.ts:286-288` |
| [`ResourceFamily`](#interface-ResourceFamily) | interface | ×2 | ×6 | One resource per key, created on first use. | `src/frontend/lib/client/state/resource.ts:203-207` |
| [`loadWithRetries`](#interface-loadWithRetries) | function | ×2 | ×2 | Run the time-limited `load` until it succeeds, again after each failure for which `isRetryDue`. Rejects once `signal`… | `src/frontend/lib/client/state/resource.ts:269-283` |
| [`revalidateStale`](#interface-revalidateStale) | function | ×2 | ×2 | Read every subscribed resource again whose first load or latest re-read failed, and run what `retryWhenStale` holds. | `src/frontend/lib/client/state/resource.ts:234-236` |
| [`HUNG_REQUEST_MS`](#interface-HUNG_REQUEST_MS) | constant | ×1 | ×1 | How long a request may go unanswered before it counts as hanging on a dead connection. | `src/frontend/lib/client/state/resource.ts:47` |
| [`resetResources`](#interface-resetResources) | function | ×1 | ×1 | Forget every value and read in progress without notifying, so one test's values never reach the next. | `src/frontend/lib/client/state/resource.ts:291-294` |
| [`retryWhenStale`](#interface-retryWhenStale) | function | ×1 | ×1 | Run `read` once at the next `revalidateStale`, unless `signal` aborted by then. | `src/frontend/lib/client/state/resource.ts:239-244` |
| [`ResourceOptions`](#interface-ResourceOptions) | interface | ×0 | ×0 |  | `src/frontend/lib/client/state/resource.ts:51-56` |

<a id="interface-refresh"></a>

**`refresh`** · `src/frontend/lib/client/state/resource.ts:227-231` · function · ×9 files · ×11 uses

```ts
export async function refresh<T>(resource: Resource<T>): Promise<void>
```

Invalidate `resource` and wait for the re-read of a held, subscribed value. A failed read keeps the value and rejects nothing.

<a id="interface-createResource"></a>

**`createResource`** · `src/frontend/lib/client/state/resource.ts:59-200` · function · ×7 files · ×26 uses

```ts
export function createResource<T>(
  read: (signal: AbortSignal) => Promise<T>,
  options?: ResourceOptions<T>,
): Resource<T>
```

Share `read`'s result between every caller and subscriber.

<a id="interface-resourceFamily"></a>

**`resourceFamily`** · `src/frontend/lib/client/state/resource.ts:210-224` · function · ×7 files · ×14 uses

```ts
export function resourceFamily<T>(
  read: (key: string, signal: AbortSignal) => Promise<T>,
  options?: ResourceOptions<T>,
): ResourceFamily<T>
```

Share `read`'s result per key, e.g. the reasoning levels of each model.

<a id="interface-Resource"></a>

**`Resource`** · `src/frontend/lib/client/state/resource.ts:6-22` · interface · ×6 files · ×16 uses

```ts
export interface Resource<T>
```

One backend value shared by every subscriber.

<a id="interface-onResourcesReset"></a>

**`onResourcesReset`** · `src/frontend/lib/client/state/resource.ts:286-288` · function · ×4 files · ×4 uses

```ts
export function onResourcesReset(forget: () => void): void
```

Run `forget` with every `resetResources`, for state kept beside a resource.

<a id="interface-ResourceFamily"></a>

**`ResourceFamily`** · `src/frontend/lib/client/state/resource.ts:203-207` · interface · ×2 files · ×6 uses

```ts
export interface ResourceFamily<T>
```

One resource per key, created on first use.

<a id="interface-loadWithRetries"></a>

**`loadWithRetries`** · `src/frontend/lib/client/state/resource.ts:269-283` · function · ×2 files · ×2 uses

```ts
export async function loadWithRetries<T>(
  load: (signal: AbortSignal) => Promise<T>,
  signal: AbortSignal,
  isRetryDue: (cause: unknown, failureCount: number) => boolean,
): Promise<T>
```

Run the time-limited `load` until it succeeds, again after each failure for which `isRetryDue`. Rejects once `signal` aborts.

<a id="interface-revalidateStale"></a>

**`revalidateStale`** · `src/frontend/lib/client/state/resource.ts:234-236` · function · ×2 files · ×2 uses

```ts
export function revalidateStale(): void
```

Read every subscribed resource again whose first load or latest re-read failed, and run what `retryWhenStale` holds.

<a id="interface-HUNG_REQUEST_MS"></a>

**`HUNG_REQUEST_MS`** · `src/frontend/lib/client/state/resource.ts:47` · constant · ×1 files · ×1 uses

```ts
export const HUNG_REQUEST_MS
```

How long a request may go unanswered before it counts as hanging on a dead connection.

<a id="interface-resetResources"></a>

**`resetResources`** · `src/frontend/lib/client/state/resource.ts:291-294` · function · ×1 files · ×1 uses

```ts
export function resetResources(): void
```

Forget every value and read in progress without notifying, so one test's values never reach the next.

<a id="interface-retryWhenStale"></a>

**`retryWhenStale`** · `src/frontend/lib/client/state/resource.ts:239-244` · function · ×1 files · ×1 uses

```ts
export function retryWhenStale(read: () => void, signal: AbortSignal): void
```

Run `read` once at the next `revalidateStale`, unless `signal` aborted by then.

<a id="interface-ResourceOptions"></a>

**`ResourceOptions`** · `src/frontend/lib/client/state/resource.ts:51-56` · interface · ×0 files · ×0 uses

```ts
export interface ResourceOptions<T>
```
