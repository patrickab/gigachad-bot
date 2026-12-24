# `packages/agent-factory/src/pool/pool.ts`

The shared queue with numbered slots by which separate factory processes take turns on limited resources.

Factory processes run independently, so their turns are coordinated through files rather than a server. Agent work folders and merges into a target branch queue through it, and a process that dies loses its place and its slot by itself. Commands that wait for cores do not: the core budget lets others than the head of its queue start.

Consumes:
- Pid locks of base/lock.ts, which count as free once their process is gone
- A choose callback of the taker that says what it gets now, or nothing when it must wait

Provides:
- Order: priority takers first, then first in, first out
- A view of who waits, by process and parent process
- The one rule for a pool's size: an environment override when it is a positive integer, else a default

Invariants:
- A taker that queues chooses only as the head of the queue or when it finds the queue empty; a child, and a pin of `pi-slots.ts`, choose without queueing. Each choice is made under the pool lock
- A child never queues; finding nothing free is an error for it, since a parent waiting for its child could deadlock the factory
- A marker name starts with pid, process start time and parent pid, in that order: the look parses it

State:
- In the pool's directory: `pool.lock`, one marker file per waiter in `waiting/`, and `<n>/hold` per numbered slot

Facts:
- A marker is written only after a first look found others queued or nothing free, so a taker that never waits never shows as waiting
- A marker still being written reads empty and joins the queue at the next look
- Markers of dead processes are removed by whoever looks next
- The pool lock waits up to 60 s because an eviction may have to stop a host process under it
- A taker can do its own work instead of sleeping between looks, and end the wait from it

## Directory

- [`packages/agent-factory/src/pool/`](../pool.md)

## Imports

- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/pool/pi-slots.ts`](pi-slots.ts.md)
- [`packages/agent-factory/src/pool/reading-folders.ts`](reading-folders.ts.md)
- [`packages/agent-factory/src/task/merge.ts`](../task/merge.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`pool`](#interface-pool) | function | ×2 | ×2 |  | `packages/agent-factory/src/pool/pool.ts:83-152` |
| [`MemoryLadder`](#interface-MemoryLadder) | type | ×1 | ×1 | Memory bounds and the size from each on, ascending from 0: a machine gets the size of the last bound it reaches. | `packages/agent-factory/src/pool/pool.ts:55` |
| [`Pool`](#interface-Pool) | interface | ×1 | ×2 |  | `packages/agent-factory/src/pool/pool.ts:40-52` |
| [`poolSize`](#interface-poolSize) | function | ×1 | ×1 | The one size rule: `override` (an env value) when a positive integer, else `fallback`. | `packages/agent-factory/src/pool/pool.ts:61-64` |
| [`sizeByMemory`](#interface-sizeByMemory) | function | ×1 | ×1 |  | `packages/agent-factory/src/pool/pool.ts:66-70` |
| [`tryHold`](#interface-tryHold) | function | ×1 | ×1 | Takes the pid lock `path` when no live process holds it: whether it was taken. | `packages/agent-factory/src/pool/pool.ts:73-81` |
| [`TakeOptions`](#interface-TakeOptions) | interface | ×0 | ×0 |  | `packages/agent-factory/src/pool/pool.ts:29-38` |
| [`Waiter`](#interface-Waiter) | interface | ×0 | ×0 | A taker that waits in the queue, read from its marker. | `packages/agent-factory/src/pool/pool.ts:20-27` |

<a id="interface-pool"></a>

**`pool`** · `packages/agent-factory/src/pool/pool.ts:83-152` · function · ×2 files · ×2 uses

```ts
export function pool<Owner>({ dir, size, pollMs }: { dir: string; size: number; pollMs: number }): Pool<Owner>
```

<a id="interface-MemoryLadder"></a>

**`MemoryLadder`** · `packages/agent-factory/src/pool/pool.ts:55` · type · ×1 files · ×1 uses

```ts
export type MemoryLadder
```

Memory bounds and the size from each on, ascending from 0: a machine gets the size of the last bound it reaches.

<a id="interface-Pool"></a>

**`Pool`** · `packages/agent-factory/src/pool/pool.ts:40-52` · interface · ×1 files · ×2 uses

```ts
export interface Pool<Owner>
```

<a id="interface-poolSize"></a>

**`poolSize`** · `packages/agent-factory/src/pool/pool.ts:61-64` · function · ×1 files · ×1 uses

```ts
export function poolSize(override: string | undefined, fallback: number): number
```

The one size rule: `override` (an env value) when a positive integer, else `fallback`.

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
