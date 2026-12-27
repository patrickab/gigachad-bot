# `packages/merge-queue/src/queue.ts`

Merges a branch into its target: waits for its turn in the target's queue, then prepares, checks, seals and lands it.…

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
