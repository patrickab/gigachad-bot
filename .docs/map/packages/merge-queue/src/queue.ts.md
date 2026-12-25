# `packages/merge-queue/src/queue.ts`

A merge in the queue of its target branch: waits for its turn, then prepares, checks (`batch.ts`), seals and moves the…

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
| [`Landed`](#interface-Landed) | interface | ×1 | ×0 |  | `packages/merge-queue/src/queue.ts:54-59` |
| [`MergeRequest`](#interface-MergeRequest) | type | ×1 | ×0 |  | `packages/merge-queue/src/queue.ts:25-52` |
| [`QueueResult`](#interface-QueueResult) | type | ×1 | ×0 |  | `packages/merge-queue/src/queue.ts:61-70` |
| [`merge`](#interface-merge) | function | ×1 | ×0 |  | `packages/merge-queue/src/queue.ts:78-88` |

<a id="interface-Landed"></a>

**`Landed`** · `packages/merge-queue/src/queue.ts:54-59` · interface · ×1 files · ×0 uses

```ts
export interface Landed
```

<a id="interface-MergeRequest"></a>

**`MergeRequest`** · `packages/merge-queue/src/queue.ts:25-52` · type · ×1 files · ×0 uses

```ts
export type MergeRequest<Stop, Run extends CheckRun>
```

<a id="interface-QueueResult"></a>

**`QueueResult`** · `packages/merge-queue/src/queue.ts:61-70` · type · ×1 files · ×0 uses

```ts
export type QueueResult<Stop, Run extends CheckRun>
```

<a id="interface-merge"></a>

**`merge`** · `packages/merge-queue/src/queue.ts:78-88` · function · ×1 files · ×0 uses

```ts
export async function merge<Stop, Run extends CheckRun>(request: MergeRequest<Stop, Run>): Promise<QueueResult<Stop, Run>>
```
