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
- An answer whose request began before the latest invalidation or direct write never becomes the value
- One caller's abort does not cancel the read for the others

State:
- Module-level sets of pending retries and reset functions; each resource holds its value and running read

Facts:
- Invalidating a value nobody subscribes to forgets it; one never loaded is not read
- A running request is awaited and followed by one more instead of being aborted, because the backend's list routes run to their end anyway; only a request older than 15 s is aborted as hung
- An invalidation in the same task a request began in does not restart it
- A failed re-read keeps the old value and is repeated only when `revalidateStale` runs
- A family never drops a member, so invalidating all members covers every key ever used
- An equality test, given to one resource, keeps the old object when the answer is the same, so nothing re-renders; without one every re-read notifies all subscribers
- With an equality test a successful but equal re-read notifies nobody, so a subscriber cannot use notifications to learn that a read succeeded

## Directory

- [`src/frontend/lib/client/state/`](../state.md)

## Imported by

- [`src/frontend/lib/client/index.ts`](../index.ts.md)
- [`src/frontend/lib/client/state/resources.ts`](resources.ts.md)
- [`src/frontend/lib/client/state/sessionRows.ts`](sessionRows.ts.md)
- [`src/frontend/lib/client/state/threadLists.ts`](threadLists.ts.md)
- [`src/frontend/lib/client/state/threadUsage.ts`](threadUsage.ts.md)
- [`src/frontend/lib/client/state/threadWorkspace.ts`](threadWorkspace.ts.md)
- [`src/frontend/vitest.setup.ts`](../../../vitest.setup.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Resource`](#interface-Resource) | interface | ×6 | ×9 | One backend value shared by every subscriber. | `src/frontend/lib/client/state/resource.ts:7-20` |
| [`createResource`](#interface-createResource) | function | ×4 | ×15 | Share `read`'s result between every caller and subscriber. An answer `same` as the value keeps the value and notifies… | `src/frontend/lib/client/state/resource.ts:50-178` |
| [`refresh`](#interface-refresh) | function | ×4 | ×6 | `invalidate` `resource`, resolving once a value subscribers see is read again. A failed read keeps that value. | `src/frontend/lib/client/state/resource.ts:202-206` |
| [`resourceFamily`](#interface-resourceFamily) | function | ×4 | ×8 | One resource per key, created on first use, e.g. the reasoning levels of each model. | `src/frontend/lib/client/state/resource.ts:188-199` |
| [`ResourceFamily`](#interface-ResourceFamily) | interface | ×1 | ×2 | One resource per key, created on first use, and the members created so far. | `src/frontend/lib/client/state/resource.ts:181-185` |
| [`resetResources`](#interface-resetResources) | function | ×1 | ×1 | Forget every resource's value and read in progress without notifying, so one test's values never reach the next. | `src/frontend/lib/client/state/resource.ts:222-225` |
| [`retryWhenStale`](#interface-retryWhenStale) | function | ×1 | ×1 | Run `read` once at the next `revalidateStale`, unless `signal` aborted by then. | `src/frontend/lib/client/state/resource.ts:214-219` |
| [`revalidateStale`](#interface-revalidateStale) | function | ×1 | ×1 | Invalidate every resource whose latest re-read failed and that no read is running for, and read failed quiet first… | `src/frontend/lib/client/state/resource.ts:209-211` |

<a id="interface-Resource"></a>

**`Resource`** · `src/frontend/lib/client/state/resource.ts:7-20` · interface · ×6 files · ×9 uses

```ts
export interface Resource<T>
```

One backend value shared by every subscriber.

<a id="interface-createResource"></a>

**`createResource`** · `src/frontend/lib/client/state/resource.ts:50-178` · function · ×4 files · ×15 uses

```ts
export function createResource<T>(
  read: (signal: AbortSignal) => Promise<T>,
  options?: { same?: (current: T, next: T) => boolean },
): Resource<T>
```

Share `read`'s result between every caller and subscriber. An answer `same` as the value keeps the value and notifies nobody.

<a id="interface-refresh"></a>

**`refresh`** · `src/frontend/lib/client/state/resource.ts:202-206` · function · ×4 files · ×6 uses

```ts
export async function refresh<T>(resource: Resource<T>): Promise<void>
```

`invalidate` `resource`, resolving once a value subscribers see is read again. A failed read keeps that value.

<a id="interface-resourceFamily"></a>

**`resourceFamily`** · `src/frontend/lib/client/state/resource.ts:188-199` · function · ×4 files · ×8 uses

```ts
export function resourceFamily<T>(read: (key: string, signal: AbortSignal) => Promise<T>): ResourceFamily<T>
```

One resource per key, created on first use, e.g. the reasoning levels of each model.

<a id="interface-ResourceFamily"></a>

**`ResourceFamily`** · `src/frontend/lib/client/state/resource.ts:181-185` · interface · ×1 files · ×2 uses

```ts
export interface ResourceFamily<T>
```

One resource per key, created on first use, and the members created so far.

<a id="interface-resetResources"></a>

**`resetResources`** · `src/frontend/lib/client/state/resource.ts:222-225` · function · ×1 files · ×1 uses

```ts
export function resetResources(): void
```

Forget every resource's value and read in progress without notifying, so one test's values never reach the next.

<a id="interface-retryWhenStale"></a>

**`retryWhenStale`** · `src/frontend/lib/client/state/resource.ts:214-219` · function · ×1 files · ×1 uses

```ts
export function retryWhenStale(read: () => void, signal: AbortSignal): void
```

Run `read` once at the next `revalidateStale`, unless `signal` aborted by then.

<a id="interface-revalidateStale"></a>

**`revalidateStale`** · `src/frontend/lib/client/state/resource.ts:209-211` · function · ×1 files · ×1 uses

```ts
export function revalidateStale(): void
```

Invalidate every resource whose latest re-read failed and that no read is running for, and read failed quiet first reads again.
