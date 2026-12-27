# `src/frontend/lib/client/state/resource.ts`

The shared cache for a value read from the backend, so many views share one copy and one request.

Lists, settings and catalogues are each one such resource. A view subscribes to it, a change invalidates it, and every subscriber sees the newly read value.

Consumes:
- One read function per value

Provides:
- At most one request at a time per value, however many callers load or invalidate it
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
| [`refresh`](#interface-refresh) | function | ×9 | ×11 | `invalidate` `resource`, resolving once a value subscribers see is read again. A failed read keeps that value. | `src/frontend/lib/client/state/resource.ts:210-214` |
| [`createResource`](#interface-createResource) | function | ×7 | ×25 | Share `read`'s result between every caller and subscriber. | `src/frontend/lib/client/state/resource.ts:55-183` |
| [`Resource`](#interface-Resource) | interface | ×5 | ×10 | One backend value shared by every subscriber. | `src/frontend/lib/client/state/resource.ts:7-20` |
| [`onResourcesReset`](#interface-onResourcesReset) | function | ×5 | ×5 | Run `forget` with every `resetResources`, for state kept beside a resource. | `src/frontend/lib/client/state/resource.ts:230-232` |
| [`resourceFamily`](#interface-resourceFamily) | function | ×5 | ×9 | One resource per key, created on first use with `options`, e.g. the reasoning levels of each model. | `src/frontend/lib/client/state/resource.ts:193-207` |
| [`HUNG_REQUEST_MS`](#interface-HUNG_REQUEST_MS) | constant | ×2 | ×2 | The startup read's bound: an outdated request older than this is aborted, it may hang on a dead connection. | `src/frontend/lib/client/state/resource.ts:47` |
| [`ResourceFamily`](#interface-ResourceFamily) | interface | ×1 | ×2 | One resource per key, created on first use, and the members created so far. | `src/frontend/lib/client/state/resource.ts:186-190` |
| [`resetResources`](#interface-resetResources) | function | ×1 | ×1 | Forget every resource's value and read in progress without notifying, so one test's values never reach the next. | `src/frontend/lib/client/state/resource.ts:235-238` |
| [`retryWhenStale`](#interface-retryWhenStale) | function | ×1 | ×1 | Run `read` once at the next `revalidateStale`, unless `signal` aborted by then. | `src/frontend/lib/client/state/resource.ts:222-227` |
| [`revalidateStale`](#interface-revalidateStale) | function | ×1 | ×1 | Invalidate every resource whose latest re-read failed and that no read is running for, and read failed quiet first… | `src/frontend/lib/client/state/resource.ts:217-219` |
| [`ResourceOptions`](#interface-ResourceOptions) | interface | ×0 | ×0 |  | `src/frontend/lib/client/state/resource.ts:49-52` |

<a id="interface-refresh"></a>

**`refresh`** · `src/frontend/lib/client/state/resource.ts:210-214` · function · ×9 files · ×11 uses

```ts
export async function refresh<T>(resource: Resource<T>): Promise<void>
```

`invalidate` `resource`, resolving once a value subscribers see is read again. A failed read keeps that value.

<a id="interface-createResource"></a>

**`createResource`** · `src/frontend/lib/client/state/resource.ts:55-183` · function · ×7 files · ×25 uses

```ts
export function createResource<T>(
  read: (signal: AbortSignal) => Promise<T>,
  options?: ResourceOptions<T>,
): Resource<T>
```

Share `read`'s result between every caller and subscriber.

<a id="interface-Resource"></a>

**`Resource`** · `src/frontend/lib/client/state/resource.ts:7-20` · interface · ×5 files · ×10 uses

```ts
export interface Resource<T>
```

One backend value shared by every subscriber.

<a id="interface-onResourcesReset"></a>

**`onResourcesReset`** · `src/frontend/lib/client/state/resource.ts:230-232` · function · ×5 files · ×5 uses

```ts
export function onResourcesReset(forget: () => void): void
```

Run `forget` with every `resetResources`, for state kept beside a resource.

<a id="interface-resourceFamily"></a>

**`resourceFamily`** · `src/frontend/lib/client/state/resource.ts:193-207` · function · ×5 files · ×9 uses

```ts
export function resourceFamily<T>(
  read: (key: string, signal: AbortSignal) => Promise<T>,
  options?: ResourceOptions<T>,
): ResourceFamily<T>
```

One resource per key, created on first use with `options`, e.g. the reasoning levels of each model.

<a id="interface-HUNG_REQUEST_MS"></a>

**`HUNG_REQUEST_MS`** · `src/frontend/lib/client/state/resource.ts:47` · constant · ×2 files · ×2 uses

```ts
export const HUNG_REQUEST_MS
```

The startup read's bound: an outdated request older than this is aborted, it may hang on a dead connection.

<a id="interface-ResourceFamily"></a>

**`ResourceFamily`** · `src/frontend/lib/client/state/resource.ts:186-190` · interface · ×1 files · ×2 uses

```ts
export interface ResourceFamily<T>
```

One resource per key, created on first use, and the members created so far.

<a id="interface-resetResources"></a>

**`resetResources`** · `src/frontend/lib/client/state/resource.ts:235-238` · function · ×1 files · ×1 uses

```ts
export function resetResources(): void
```

Forget every resource's value and read in progress without notifying, so one test's values never reach the next.

<a id="interface-retryWhenStale"></a>

**`retryWhenStale`** · `src/frontend/lib/client/state/resource.ts:222-227` · function · ×1 files · ×1 uses

```ts
export function retryWhenStale(read: () => void, signal: AbortSignal): void
```

Run `read` once at the next `revalidateStale`, unless `signal` aborted by then.

<a id="interface-revalidateStale"></a>

**`revalidateStale`** · `src/frontend/lib/client/state/resource.ts:217-219` · function · ×1 files · ×1 uses

```ts
export function revalidateStale(): void
```

Invalidate every resource whose latest re-read failed and that no read is running for, and read failed quiet first reads again.

<a id="interface-ResourceOptions"></a>

**`ResourceOptions`** · `src/frontend/lib/client/state/resource.ts:49-52` · interface · ×0 files · ×0 uses

```ts
export interface ResourceOptions<T>
```
