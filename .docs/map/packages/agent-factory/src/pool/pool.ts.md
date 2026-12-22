# `packages/agent-factory/src/pool/pool.ts`

The one slot queue (contract slot-pool): pi-slots and the test and gates queues are built on it.

## Directory

- [`packages/agent-factory/src/pool/`](../pool.md)

## Imports

- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/pool/pi-slots.ts`](pi-slots.ts.md)
- [`packages/agent-factory/src/pool/test-slots.ts`](test-slots.ts.md)
- [`packages/agent-factory/src/task/merge.ts`](../task/merge.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`pool`](#interface-pool) | function | ×3 | ×3 |  | `packages/agent-factory/src/pool/pool.ts:83-152` |
| [`Pool`](#interface-Pool) | interface | ×2 | ×3 |  | `packages/agent-factory/src/pool/pool.ts:40-52` |
| [`poolSize`](#interface-poolSize) | function | ×2 | ×3 | The one size rule: `override` (an env value) when a positive integer, else `fallback`. | `packages/agent-factory/src/pool/pool.ts:61-64` |
| [`MemoryLadder`](#interface-MemoryLadder) | type | ×1 | ×1 | Memory bounds and the size from each on, ascending from 0: a machine gets the size of the last bound it reaches. | `packages/agent-factory/src/pool/pool.ts:55` |
| [`sizeByMemory`](#interface-sizeByMemory) | function | ×1 | ×1 |  | `packages/agent-factory/src/pool/pool.ts:66-70` |
| [`tryHold`](#interface-tryHold) | function | ×1 | ×1 | Takes the pid lock `path` when no live process holds it: whether it was taken. | `packages/agent-factory/src/pool/pool.ts:73-81` |
| [`TakeOptions`](#interface-TakeOptions) | interface | ×0 | ×0 |  | `packages/agent-factory/src/pool/pool.ts:29-38` |
| [`Waiter`](#interface-Waiter) | interface | ×0 | ×0 | A taker that waits in the queue, read from its marker. | `packages/agent-factory/src/pool/pool.ts:20-27` |

<a id="interface-pool"></a>

**`pool`** · `packages/agent-factory/src/pool/pool.ts:83-152` · function · ×3 files · ×3 uses

```ts
export function pool<Owner>({ dir, size, pollMs }: { dir: string; size: number; pollMs: number }): Pool<Owner>
```

<a id="interface-Pool"></a>

**`Pool`** · `packages/agent-factory/src/pool/pool.ts:40-52` · interface · ×2 files · ×3 uses

```ts
export interface Pool<Owner>
```

<a id="interface-poolSize"></a>

**`poolSize`** · `packages/agent-factory/src/pool/pool.ts:61-64` · function · ×2 files · ×3 uses

```ts
export function poolSize(override: string | undefined, fallback: number): number
```

The one size rule: `override` (an env value) when a positive integer, else `fallback`.

<a id="interface-MemoryLadder"></a>

**`MemoryLadder`** · `packages/agent-factory/src/pool/pool.ts:55` · type · ×1 files · ×1 uses

```ts
export type MemoryLadder
```

Memory bounds and the size from each on, ascending from 0: a machine gets the size of the last bound it reaches.

<a id="interface-sizeByMemory"></a>

**`sizeByMemory`** · `packages/agent-factory/src/pool/pool.ts:66-70` · function · ×1 files · ×1 uses

```ts
export function sizeByMemory(memoryBytes: number, ladder: MemoryLadder): number
```

<a id="interface-tryHold"></a>

**`tryHold`** · `packages/agent-factory/src/pool/pool.ts:73-81` · function · ×1 files · ×1 uses

```ts
export async function tryHold(path: string): Promise<boolean>
```

Takes the pid lock `path` when no live process holds it: whether it was taken.

<a id="interface-TakeOptions"></a>

**`TakeOptions`** · `packages/agent-factory/src/pool/pool.ts:29-38` · interface · ×0 files · ×0 uses

```ts
export interface TakeOptions<Taken>
```

<a id="interface-Waiter"></a>

**`Waiter`** · `packages/agent-factory/src/pool/pool.ts:20-27` · interface · ×0 files · ×0 uses

```ts
export interface Waiter<Owner>
```

A taker that waits in the queue, read from its marker.
