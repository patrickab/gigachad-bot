# `src/frontend/lib/resource.ts`

Shared store for backend values every mounted tab reads, e.g. the model catalog. Consumes one read function per value.…

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imported by

- [`src/frontend/contexts/ProjectContext.tsx`](../contexts/ProjectContext.tsx.md)
- [`src/frontend/features/navigation/BranchContext.tsx`](../features/navigation/BranchContext.tsx.md)
- [`src/frontend/features/navigation/useWorktrees.tsx`](../features/navigation/useWorktrees.tsx.md)
- [`src/frontend/hooks/useResource.ts`](../hooks/useResource.ts.md)
- [`src/frontend/lib/backend/resources.ts`](backend/resources.ts.md)
- [`src/frontend/vitest.setup.ts`](../vitest.setup.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`refresh`](#interface-refresh) | function | ×4 | ×6 | `invalidate` `resource`, resolving once a value subscribers see is read again. A failed read keeps that value. | `src/frontend/lib/resource.ts:202-206` |
| [`Resource`](#interface-Resource) | interface | ×2 | ×3 | One backend value shared by every subscriber. | `src/frontend/lib/resource.ts:7-20` |
| [`ResourceFamily`](#interface-ResourceFamily) | interface | ×1 | ×2 | One resource per key, created on first use, and the members created so far. | `src/frontend/lib/resource.ts:181-185` |
| [`createResource`](#interface-createResource) | function | ×1 | ×11 | Share `read`'s result between every caller and subscriber. An answer `same` as the value keeps the value and notifies… | `src/frontend/lib/resource.ts:50-178` |
| [`resetResources`](#interface-resetResources) | function | ×1 | ×1 | Forget every resource's value and read in progress without notifying, so one test's values never reach the next. | `src/frontend/lib/resource.ts:222-225` |
| [`resourceFamily`](#interface-resourceFamily) | function | ×1 | ×5 | One resource per key, created on first use, e.g. the reasoning levels of each model. | `src/frontend/lib/resource.ts:188-199` |
| [`retryWhenStale`](#interface-retryWhenStale) | function | ×1 | ×1 | Run `read` once at the next `revalidateStale`, unless `signal` aborted by then. | `src/frontend/lib/resource.ts:214-219` |
| [`revalidateStale`](#interface-revalidateStale) | function | ×1 | ×1 | Invalidate every resource whose latest re-read failed and that no read is running for, and read failed quiet first… | `src/frontend/lib/resource.ts:209-211` |

<a id="interface-refresh"></a>

**`refresh`** · `src/frontend/lib/resource.ts:202-206` · function · ×4 files · ×6 uses

```ts
export async function refresh<T>(resource: Resource<T>): Promise<void>
```

`invalidate` `resource`, resolving once a value subscribers see is read again. A failed read keeps that value.

<a id="interface-Resource"></a>

**`Resource`** · `src/frontend/lib/resource.ts:7-20` · interface · ×2 files · ×3 uses

```ts
export interface Resource<T>
```

One backend value shared by every subscriber.

<a id="interface-ResourceFamily"></a>

**`ResourceFamily`** · `src/frontend/lib/resource.ts:181-185` · interface · ×1 files · ×2 uses

```ts
export interface ResourceFamily<T>
```

One resource per key, created on first use, and the members created so far.

<a id="interface-createResource"></a>

**`createResource`** · `src/frontend/lib/resource.ts:50-178` · function · ×1 files · ×11 uses

```ts
export function createResource<T>(
  read: (signal: AbortSignal) => Promise<T>,
  options?: { same?: (current: T, next: T) => boolean },
): Resource<T>
```

Share `read`'s result between every caller and subscriber. An answer `same` as the value keeps the value and notifies nobody.

<a id="interface-resetResources"></a>

**`resetResources`** · `src/frontend/lib/resource.ts:222-225` · function · ×1 files · ×1 uses

```ts
export function resetResources(): void
```

Forget every resource's value and read in progress without notifying, so one test's values never reach the next.

<a id="interface-resourceFamily"></a>

**`resourceFamily`** · `src/frontend/lib/resource.ts:188-199` · function · ×1 files · ×5 uses

```ts
export function resourceFamily<T>(read: (key: string, signal: AbortSignal) => Promise<T>): ResourceFamily<T>
```

One resource per key, created on first use, e.g. the reasoning levels of each model.

<a id="interface-retryWhenStale"></a>

**`retryWhenStale`** · `src/frontend/lib/resource.ts:214-219` · function · ×1 files · ×1 uses

```ts
export function retryWhenStale(read: () => void, signal: AbortSignal): void
```

Run `read` once at the next `revalidateStale`, unless `signal` aborted by then.

<a id="interface-revalidateStale"></a>

**`revalidateStale`** · `src/frontend/lib/resource.ts:209-211` · function · ×1 files · ×1 uses

```ts
export function revalidateStale(): void
```

Invalidate every resource whose latest re-read failed and that no read is running for, and read failed quiet first reads again.
