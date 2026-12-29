# `packages/memory-store/ts/slot-pool.ts`

A queue through which processes share a limited number of slots, coordinated by files in one folder.

Consumes:
- Pid lock files and process start times

Provides:
- Taking turns first in first out; a slot whose holder died is free again
- A taker marked as a child chooses at once and fails when nothing is free

Invariants:
- Releases of different age share a pool folder, so its layout stays compatible: `pool.lock` (serialises every choice), `waiting/<pid>-<start>-<parent pid>-<uuid>` markers and `<n>/hold` for slot n
- No temporary file may be created inside `waiting/`: releases that fail on a partial marker parse every file there

State:
- The pool folder on disk

Facts:
- Markers carry `priority: false` only for older releases that share the folder; the queue here is ordered by time alone, also for a marker that says `true`
- A marker is written only after a first try found nothing free
- A marker is written beside `waiting/` as `<name>.tmp` and renamed in, so it appears whole; one that does not parse is skipped, since older releases write theirs in place
- Looking at the queue removes the markers and marker drafts of dead processes; a draft is a `.tmp` file of the pool folder whose name starts with digits and a dash, other temp files are left

## Directory

- [`packages/memory-store/ts/`](../ts.md)

## Imports

- [`packages/memory-store/ts/lock.ts`](lock.ts.md)
- [`packages/memory-store/ts/util.ts`](util.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Pool`](#interface-Pool) | interface | ×0 | ×0 |  | `packages/memory-store/ts/slot-pool.ts:32-47` |
| [`TakeOptions`](#interface-TakeOptions) | interface | ×0 | ×0 |  | `packages/memory-store/ts/slot-pool.ts:21-30` |
| [`Waiter`](#interface-Waiter) | interface | ×0 | ×0 | A taker that waits in the queue. | `packages/memory-store/ts/slot-pool.ts:12-19` |
| [`pool`](#interface-pool) | function | ×0 | ×0 |  | `packages/memory-store/ts/slot-pool.ts:84-161` |
| [`tryHold`](#interface-tryHold) | function | ×0 | ×0 | Takes the pid lock `path` unless a live process holds it; true when taken. | `packages/memory-store/ts/slot-pool.ts:53-61` |

<a id="interface-Pool"></a>

**`Pool`** · `packages/memory-store/ts/slot-pool.ts:32-47` · interface · ×0 files · ×0 uses

```ts
export interface Pool<Owner>
```

<a id="interface-TakeOptions"></a>

**`TakeOptions`** · `packages/memory-store/ts/slot-pool.ts:21-30` · interface · ×0 files · ×0 uses

```ts
export interface TakeOptions<Taken>
```

<a id="interface-Waiter"></a>

**`Waiter`** · `packages/memory-store/ts/slot-pool.ts:12-19` · interface · ×0 files · ×0 uses

```ts
export interface Waiter<Owner>
```

A taker that waits in the queue.

<a id="interface-pool"></a>

**`pool`** · `packages/memory-store/ts/slot-pool.ts:84-161` · function · ×0 files · ×0 uses

```ts
export function pool<Owner>({ dir, size, pollMs }: { dir: string; size: number; pollMs: number }): Pool<Owner>
```

<a id="interface-tryHold"></a>

**`tryHold`** · `packages/memory-store/ts/slot-pool.ts:53-61` · function · ×0 files · ×0 uses

```ts
export async function tryHold(path: string): Promise<boolean>
```

Takes the pid lock `path` unless a live process holds it; true when taken.
