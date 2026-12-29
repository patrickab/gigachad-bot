# `packages/merge-queue/src/batch.ts`

Lets merges waiting in the queue share one check run by testing them as one stack.

The merge holding the turn stacks the merges behind it onto its own commit and runs the checks once; each of them still lands in its own turn. Only the verdict is shared, and a merge tests alone when in doubt or after its batch failed.

Consumes:
- The caller's checks and sharing rules: the key of equal checks, the largest batch, how to stack a branch, which files need no new run
- The waiting merges of the queue and `batch.json` in the queue's folder
- `memory-store` for the atomic write

Provides:
- Whether an earlier batch already passed these checks on a candidate's files
- One check run over a stack of at least two merges, or the answer to test alone
- The types of candidate, checks and queued merge

Invariants:
- A batch's pass counts for a merge only if its files differ from the stack up to it in unchecked or dropped files alone, under the same key
- `QueuedMerge` and the verdict get only optional new fields, because older factory releases read and write them
- The verdict is written only by the holder of the queue's turn, so it has no lock

State:
- `batch.json` per target queue: the key, the stack tested per branch, the dropped files and the ids of a failed batch

Facts:
- The stack stops at the first waiting merge with another key or from a failed batch; a branch that cannot be stacked is only left out
- A killed run writes no verdict
- A run that throws counts as a failed batch
- An unreadable verdict or a failed or truncated diff means test alone; a failed write only loses the sharing

## Directory

- [`packages/merge-queue/src/`](../src.md)

## Imports

- [`packages/merge-queue/src/commands.ts`](commands.ts.md)

## Imported by

- [`packages/merge-queue/src/index.ts`](index.ts.md)
- [`packages/merge-queue/src/queue.ts`](queue.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Candidate`](#interface-Candidate) | interface | ×2 | ×4 | What one attempt would land, once the caller prepared the branch. | `packages/merge-queue/src/batch.ts:11-18` |
| [`CheckRun`](#interface-CheckRun) | interface | ×2 | ×8 |  | `packages/merge-queue/src/batch.ts:20-22` |
| [`Checks`](#interface-Checks) | interface | ×2 | ×1 |  | `packages/merge-queue/src/batch.ts:30-34` |
| [`CheckSubject`](#interface-CheckSubject) | type | ×1 | ×0 |  | `packages/merge-queue/src/batch.ts:24-28` |
| [`QueuedMerge`](#interface-QueuedMerge) | interface | ×1 | ×4 | Older factory releases read and write `QueuedMerge` and `BatchVerdict` too: add only optional fields. | `packages/merge-queue/src/batch.ts:50-56` |
| [`Sharing`](#interface-Sharing) | interface | ×1 | ×0 |  | `packages/merge-queue/src/batch.ts:36-47` |
| [`isTestedInBatch`](#interface-isTestedInBatch) | function | ×1 | ×1 | Whether a batch passed these checks on the candidate's files, unchecked and dropped files aside. | `packages/merge-queue/src/batch.ts:91-100` |
| [`testBatch`](#interface-testBatch) | function | ×1 | ×1 | Tests `self` in a batch: returns the passed run, or null when `self` must test alone. | `packages/merge-queue/src/batch.ts:130-161` |

<a id="interface-Candidate"></a>

**`Candidate`** · `packages/merge-queue/src/batch.ts:11-18` · interface · ×2 files · ×4 uses

```ts
export interface Candidate
```

What one attempt would land, once the caller prepared the branch.

<a id="interface-CheckRun"></a>

**`CheckRun`** · `packages/merge-queue/src/batch.ts:20-22` · interface · ×2 files · ×8 uses

```ts
export interface CheckRun
```

<a id="interface-Checks"></a>

**`Checks`** · `packages/merge-queue/src/batch.ts:30-34` · interface · ×2 files · ×1 uses

```ts
export interface Checks<Run extends CheckRun>
```

<a id="interface-CheckSubject"></a>

**`CheckSubject`** · `packages/merge-queue/src/batch.ts:24-28` · type · ×1 files · ×0 uses

```ts
export type CheckSubject
```

<a id="interface-QueuedMerge"></a>

**`QueuedMerge`** · `packages/merge-queue/src/batch.ts:50-56` · interface · ×1 files · ×4 uses

```ts
export interface QueuedMerge
```

Older factory releases read and write `QueuedMerge` and `BatchVerdict` too: add only optional fields.

<a id="interface-Sharing"></a>

**`Sharing`** · `packages/merge-queue/src/batch.ts:36-47` · interface · ×1 files · ×0 uses

```ts
export interface Sharing
```

<a id="interface-isTestedInBatch"></a>

**`isTestedInBatch`** · `packages/merge-queue/src/batch.ts:91-100` · function · ×1 files · ×1 uses

```ts
export async function isTestedInBatch({ exec, cwd, queueDir, self, sharing, candidate }: Batch): Promise<boolean>
```

Whether a batch passed these checks on the candidate's files, unchecked and dropped files aside.

<a id="interface-testBatch"></a>

**`testBatch`** · `packages/merge-queue/src/batch.ts:130-161` · function · ×1 files · ×1 uses

```ts
export async function testBatch<Run extends CheckRun>(
  batch: Batch,
  { waiting, run, status }: { waiting: readonly QueuedMerge[]; run: Checks<Run>["run"]; status: (text: string) => void },
): Promise<Run | null>
```

Tests `self` in a batch: returns the passed run, or null when `self` must test alone.
