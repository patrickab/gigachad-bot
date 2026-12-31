# `src/frontend/lib/client/state/resource.ts`

The shared cache for a value read from the backend, so many views share one copy and one request.

Lists, settings and catalogues are each one such resource. A view subscribes to it, a change invalidates it, and every subscriber sees the newly read value.

Consumes:
- One read function per value

Provides:
- At most one request at a time per value, however many callers load or invalidate it
- A forced re-read that also reads a value never loaded and leaves a running read alone unless it hangs
- Families of resources by key, a re-read that can be awaited, and a retry of failed re-reads
- A reset of every value between tests, which modules keeping state beside a resource can join

Invariants:
- An answer whose request began in an earlier task than the latest invalidation or direct write never becomes the value
- One caller's abort does not cancel the read for the others

State:
- Module-level sets of pending retries and reset functions; each resource holds its value and running read

Facts:
- Invalidating a value nobody subscribes to forgets it; one never loaded is not read
- A running request is awaited and followed by one more instead of being aborted, because the backend's list routes run to their end anyway; only a request older than 15 s is aborted as hung
- An invalidation in the same task a request began in does not restart it
- A failed re-read keeps the old value and is repeated when `revalidateStale` runs, or by the next load or invalidation
- A family never drops a member, so invalidating all members covers every key ever used
- An equality test, given to one resource or to a whole family, keeps the old object when the answer is the same, so nothing re-renders; without one every re-read notifies all subscribers
- With an equality test a successful but equal re-read notifies nobody, so a subscriber cannot use notifications to learn that a read succeeded

## Directory

- [`src/frontend/lib/client/state/`](../state.md)

## Imported by

- [`src/frontend/lib/client/index.ts`](../index.ts.md)
- [`src/frontend/lib/client/state/documentChanges.ts`](documentChanges.ts.md)
- [`src/frontend/lib/client/state/factoryReads.ts`](factoryReads.ts.md)
- [`src/frontend/lib/client/state/resources.ts`](resources.ts.md)
- [`src/frontend/lib/client/state/sessionRows.ts`](sessionRows.ts.md)
- [`src/frontend/lib/client/state/threadLists.ts`](threadLists.ts.md)
- [`src/frontend/lib/client/state/threadUsage.ts`](threadUsage.ts.md)
- [`src/frontend/lib/client/state/threadWorkspace.ts`](threadWorkspace.ts.md)
- [`src/frontend/vitest.setup.ts`](../../../vitest.setup.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`refresh`](#interface-refresh) | function | ×9 | ×11 | Invalidate `resource` and wait for the re-read of a subscribed value. A failed read keeps the value and rejects nothing. | `src/frontend/lib/client/state/resource.ts:208-212` |
| [`createResource`](#interface-createResource) | function | ×6 | ×25 | Share `read`'s result between every caller and subscriber. | `src/frontend/lib/client/state/resource.ts:50-181` |
| [`resourceFamily`](#interface-resourceFamily) | function | ×6 | ×12 | Share `read`'s result per key, e.g. the reasoning levels of each model. | `src/frontend/lib/client/state/resource.ts:191-205` |
| [`Resource`](#interface-Resource) | interface | ×4 | ×12 | One backend value shared by every subscriber. | `src/frontend/lib/client/state/resource.ts:4-19` |
| [`onResourcesReset`](#interface-onResourcesReset) | function | ×4 | ×4 | Run `forget` with every `resetResources`, for state kept beside a resource. | `src/frontend/lib/client/state/resource.ts:228-230` |
| [`HUNG_REQUEST_MS`](#interface-HUNG_REQUEST_MS) | constant | ×1 | ×1 | How long a request may go unanswered before it counts as hanging on a dead connection. | `src/frontend/lib/client/state/resource.ts:42` |
| [`ResourceFamily`](#interface-ResourceFamily) | interface | ×1 | ×5 | One resource per key, created on first use. | `src/frontend/lib/client/state/resource.ts:184-188` |
| [`resetResources`](#interface-resetResources) | function | ×1 | ×1 | Forget every value and read in progress without notifying, so one test's values never reach the next. | `src/frontend/lib/client/state/resource.ts:233-236` |
| [`retryWhenStale`](#interface-retryWhenStale) | function | ×1 | ×1 | Run `read` once at the next `revalidateStale`, unless `signal` aborted by then. | `src/frontend/lib/client/state/resource.ts:220-225` |
| [`revalidateStale`](#interface-revalidateStale) | function | ×1 | ×1 | Read every resource again whose latest re-read failed, and run what `retryWhenStale` holds. | `src/frontend/lib/client/state/resource.ts:215-217` |
| [`ResourceOptions`](#interface-ResourceOptions) | interface | ×0 | ×0 |  | `src/frontend/lib/client/state/resource.ts:44-47` |

<a id="interface-refresh"></a>

**`refresh`** · `src/frontend/lib/client/state/resource.ts:208-212` · function · ×9 files · ×11 uses

```ts
export async function refresh<T>(resource: Resource<T>): Promise<void>
```

Invalidate `resource` and wait for the re-read of a subscribed value. A failed read keeps the value and rejects nothing.

<a id="interface-createResource"></a>

**`createResource`** · `src/frontend/lib/client/state/resource.ts:50-181` · function · ×6 files · ×25 uses

```ts
export function createResource<T>(
  read: (signal: AbortSignal) => Promise<T>,
  options?: ResourceOptions<T>,
): Resource<T>
```

Share `read`'s result between every caller and subscriber.

<a id="interface-resourceFamily"></a>

**`resourceFamily`** · `src/frontend/lib/client/state/resource.ts:191-205` · function · ×6 files · ×12 uses

```ts
export function resourceFamily<T>(
  read: (key: string, signal: AbortSignal) => Promise<T>,
  options?: ResourceOptions<T>,
): ResourceFamily<T>
```

Share `read`'s result per key, e.g. the reasoning levels of each model.

<a id="interface-Resource"></a>

**`Resource`** · `src/frontend/lib/client/state/resource.ts:4-19` · interface · ×4 files · ×12 uses

```ts
export interface Resource<T>
```

One backend value shared by every subscriber.

<a id="interface-onResourcesReset"></a>

**`onResourcesReset`** · `src/frontend/lib/client/state/resource.ts:228-230` · function · ×4 files · ×4 uses

```ts
export function onResourcesReset(forget: () => void): void
```

Run `forget` with every `resetResources`, for state kept beside a resource.

<a id="interface-HUNG_REQUEST_MS"></a>

**`HUNG_REQUEST_MS`** · `src/frontend/lib/client/state/resource.ts:42` · constant · ×1 files · ×1 uses

```ts
export const HUNG_REQUEST_MS
```

How long a request may go unanswered before it counts as hanging on a dead connection.

<a id="interface-ResourceFamily"></a>

**`ResourceFamily`** · `src/frontend/lib/client/state/resource.ts:184-188` · interface · ×1 files · ×5 uses

```ts
export interface ResourceFamily<T>
```

One resource per key, created on first use.

<a id="interface-resetResources"></a>

**`resetResources`** · `src/frontend/lib/client/state/resource.ts:233-236` · function · ×1 files · ×1 uses

```ts
export function resetResources(): void
```

Forget every value and read in progress without notifying, so one test's values never reach the next.

<a id="interface-retryWhenStale"></a>

**`retryWhenStale`** · `src/frontend/lib/client/state/resource.ts:220-225` · function · ×1 files · ×1 uses

```ts
export function retryWhenStale(read: () => void, signal: AbortSignal): void
```

Run `read` once at the next `revalidateStale`, unless `signal` aborted by then.

<a id="interface-revalidateStale"></a>

**`revalidateStale`** · `src/frontend/lib/client/state/resource.ts:215-217` · function · ×1 files · ×1 uses

```ts
export function revalidateStale(): void
```

Read every resource again whose latest re-read failed, and run what `retryWhenStale` holds.

<a id="interface-ResourceOptions"></a>

**`ResourceOptions`** · `src/frontend/lib/client/state/resource.ts:44-47` · interface · ×0 files · ×0 uses

```ts
export interface ResourceOptions<T>
```
