# `packages/merge-queue/src/queue.ts`

Runs one merge: waits its turn for the target branch, then prepares, checks, seals and lands it.

The caller supplies what each step does; this file owns their order, the retries and the turn, which lasts until the caller's after-landing step has finished. A branch or target that moved during an attempt starts another one.

Consumes:
- The caller's callbacks: while waiting, prepare, checks, seal, refresh the target, before the move, after landing
- The slot pool of `memory-store`, one slot per target under the git common dir
- Batch sharing and the locked branch move of this package

Provides:
- `merge`, with a result that says landed, stopped by the caller, checks failed, cancelled, branch moved, or why the target was not moved
- Turns per target in queue order; merges into different targets do not wait for each other

Invariants:
- A check result, pass or failure, does not count if the merged branch moved during the run
- The queue folder name stays, because older factory releases queue there too

State:
- One queue folder per target: `factory-merge-pool/targets/<encoded branch>` in the git common dir

Facts:
- A commit that reaches the merged branch after the last look is not landed
- The last attempt skips the looks before the move; the move itself still refuses a target that moved
- A proven candidate or one covered by a batch verdict runs no checks, so `checked` is not called
- `skipsQueue` takes no turn and is typed for merges without checks only
- A throw from `landed` comes after the target has moved

## Directory

- [`packages/merge-queue/src/`](../src.md)

## Imports

- [`packages/merge-queue/src/batch.ts`](batch.ts.md)
- [`packages/merge-queue/src/commands.ts`](commands.ts.md)
- [`packages/merge-queue/src/move.ts`](move.ts.md)

## Imported by

- [`packages/merge-queue/src/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Landed`](#interface-Landed) | interface | ×1 | ×0 |  | `packages/merge-queue/src/queue.ts:45-50` |
| [`MergeRequest`](#interface-MergeRequest) | type | ×1 | ×0 |  | `packages/merge-queue/src/queue.ts:17-43` |
| [`QueueResult`](#interface-QueueResult) | type | ×1 | ×0 |  | `packages/merge-queue/src/queue.ts:52-60` |
| [`merge`](#interface-merge) | function | ×1 | ×0 |  | `packages/merge-queue/src/queue.ts:67-77` |

<a id="interface-Landed"></a>

**`Landed`** · `packages/merge-queue/src/queue.ts:45-50` · interface · ×1 files · ×0 uses

```ts
export interface Landed
```

<a id="interface-MergeRequest"></a>

**`MergeRequest`** · `packages/merge-queue/src/queue.ts:17-43` · type · ×1 files · ×0 uses

```ts
export type MergeRequest<Stop, Run extends CheckRun>
```

<a id="interface-QueueResult"></a>

**`QueueResult`** · `packages/merge-queue/src/queue.ts:52-60` · type · ×1 files · ×0 uses

```ts
export type QueueResult<Stop, Run extends CheckRun>
```

<a id="interface-merge"></a>

**`merge`** · `packages/merge-queue/src/queue.ts:67-77` · function · ×1 files · ×0 uses

```ts
export async function merge<Stop, Run extends CheckRun>(request: MergeRequest<Stop, Run>): Promise<QueueResult<Stop, Run>>
```
