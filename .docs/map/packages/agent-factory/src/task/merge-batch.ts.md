# `packages/agent-factory/src/task/merge-batch.ts`

Batches of the merge queue (`merge.ts`): the merge whose turn it is tests itself and the merges waiting behind it as…

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/gates.ts`](gates.ts.md)

## Imported by

- [`packages/agent-factory/src/task/merge.ts`](merge.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`QueuedMerge`](#interface-QueuedMerge) | interface | ×1 | ×2 | What a merge's queue marker says of it. | `packages/agent-factory/src/task/merge-batch.ts:22-29` |
| [`isTestedInBatch`](#interface-isTestedInBatch) | function | ×1 | ×1 | Whether a batch passed these gates on the files of `head`; pages and the changelog rendered into a landing before it do… | `packages/agent-factory/src/task/merge-batch.ts:61-68` |
| [`testBatch`](#interface-testBatch) | function | ×1 | ×1 | Tests `self` with the merges of `waiting` it can share a run with, at most `size` together: the passed run, or null… | `packages/agent-factory/src/task/merge-batch.ts:74-116` |

<a id="interface-QueuedMerge"></a>

**`QueuedMerge`** · `packages/agent-factory/src/task/merge-batch.ts:22-29` · interface · ×1 files · ×2 uses

```ts
export interface QueuedMerge
```

What a merge's queue marker says of it.

<a id="interface-isTestedInBatch"></a>

**`isTestedInBatch`** · `packages/agent-factory/src/task/merge-batch.ts:61-68` · function · ×1 files · ×1 uses

```ts
export async function isTestedInBatch({ exec, root, queueDir, self, head }: BatchInput): Promise<boolean>
```

Whether a batch passed these gates on the files of `head`; pages and the changelog rendered into a landing before it do not count.

<a id="interface-testBatch"></a>

**`testBatch`** · `packages/agent-factory/src/task/merge-batch.ts:74-116` · function · ×1 files · ×1 uses

```ts
export async function testBatch(
  input: BatchInput & { waiting: readonly QueuedMerge[]; size: number; run: (stack: string, merges: number) => Promise<GateRun>; status: (text: string) => void },
): Promise<GateRun | null>
```

Tests `self` with the merges of `waiting` it can share a run with, at most `size` together: the passed run, or null
when `self` must test alone. `run` runs the gates on a commit outside the merge's own worktree.
