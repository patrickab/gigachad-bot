# `packages/memory-store/ts/slot-pool.ts`

The one slot queue (`memory-store/slot-pool`): the factory's pi-slots and reading folders and the merge queues are…

## Directory

- [`packages/memory-store/ts/`](../ts.md)

## Imports

- [`packages/memory-store/ts/lock.ts`](lock.ts.md)
- [`packages/memory-store/ts/util.ts`](util.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Pool`](#interface-Pool) | interface | ×0 | ×0 |  | `packages/memory-store/ts/slot-pool.ts:42-54` |
| [`TakeOptions`](#interface-TakeOptions) | interface | ×0 | ×0 |  | `packages/memory-store/ts/slot-pool.ts:31-40` |
| [`Waiter`](#interface-Waiter) | interface | ×0 | ×0 | A taker that waits in the queue, read from its marker. | `packages/memory-store/ts/slot-pool.ts:22-29` |
| [`pool`](#interface-pool) | function | ×0 | ×0 |  | `packages/memory-store/ts/slot-pool.ts:70-139` |
| [`tryHold`](#interface-tryHold) | function | ×0 | ×0 | Takes the pid lock `path` when no live process holds it: whether it was taken. | `packages/memory-store/ts/slot-pool.ts:60-68` |

<a id="interface-Pool"></a>

**`Pool`** · `packages/memory-store/ts/slot-pool.ts:42-54` · interface · ×0 files · ×0 uses

```ts
export interface Pool<Owner>
```

<a id="interface-TakeOptions"></a>

**`TakeOptions`** · `packages/memory-store/ts/slot-pool.ts:31-40` · interface · ×0 files · ×0 uses

```ts
export interface TakeOptions<Taken>
```

<a id="interface-Waiter"></a>

**`Waiter`** · `packages/memory-store/ts/slot-pool.ts:22-29` · interface · ×0 files · ×0 uses

```ts
export interface Waiter<Owner>
```

A taker that waits in the queue, read from its marker.

<a id="interface-pool"></a>

**`pool`** · `packages/memory-store/ts/slot-pool.ts:70-139` · function · ×0 files · ×0 uses

```ts
export function pool<Owner>({ dir, size, pollMs }: { dir: string; size: number; pollMs: number }): Pool<Owner>
```

<a id="interface-tryHold"></a>

**`tryHold`** · `packages/memory-store/ts/slot-pool.ts:60-68` · function · ×0 files · ×0 uses

```ts
export async function tryHold(path: string): Promise<boolean>
```

Takes the pid lock `path` when no live process holds it: whether it was taken.
