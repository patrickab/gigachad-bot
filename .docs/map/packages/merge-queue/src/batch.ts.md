# `packages/merge-queue/src/batch.ts`

Batches of the merge queue (`queue.ts`): the merge whose turn it is tests itself and the merges waiting behind it as…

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
| [`Candidate`](#interface-Candidate) | interface | ×2 | ×4 | What one attempt would land, once the caller prepared the branch. | `packages/merge-queue/src/batch.ts:21-28` |
| [`CheckRun`](#interface-CheckRun) | interface | ×2 | ×8 | The factory's `GateRun` is assignable as it is. | `packages/merge-queue/src/batch.ts:31-33` |
| [`Checks`](#interface-Checks) | interface | ×2 | ×1 |  | `packages/merge-queue/src/batch.ts:41-46` |
| [`CheckSubject`](#interface-CheckSubject) | type | ×1 | ×0 |  | `packages/merge-queue/src/batch.ts:35-39` |
| [`QueuedMerge`](#interface-QueuedMerge) | interface | ×1 | ×4 | What a merge's queue marker says of it. | `packages/merge-queue/src/batch.ts:62-68` |
| [`Sharing`](#interface-Sharing) | interface | ×1 | ×0 |  | `packages/merge-queue/src/batch.ts:48-59` |
| [`isTestedInBatch`](#interface-isTestedInBatch) | function | ×1 | ×1 | Whether a batch passed these checks on the files of the candidate, unchecked and dropped files aside. | `packages/merge-queue/src/batch.ts:104-113` |
| [`testBatch`](#interface-testBatch) | function | ×1 | ×1 | Tests `self` with the merges it can share a run with: the passed run, or null when `self` must test alone. | `packages/merge-queue/src/batch.ts:143-174` |

<a id="interface-Candidate"></a>

**`Candidate`** · `packages/merge-queue/src/batch.ts:21-28` · interface · ×2 files · ×4 uses

```ts
export interface Candidate
```

What one attempt would land, once the caller prepared the branch.

<a id="interface-CheckRun"></a>

**`CheckRun`** · `packages/merge-queue/src/batch.ts:31-33` · interface · ×2 files · ×8 uses

```ts
export interface CheckRun
```

The factory's `GateRun` is assignable as it is.

<a id="interface-Checks"></a>

**`Checks`** · `packages/merge-queue/src/batch.ts:41-46` · interface · ×2 files · ×1 uses

```ts
export interface Checks<Run extends CheckRun>
```

<a id="interface-CheckSubject"></a>

**`CheckSubject`** · `packages/merge-queue/src/batch.ts:35-39` · type · ×1 files · ×0 uses

```ts
export type CheckSubject
```

<a id="interface-QueuedMerge"></a>

**`QueuedMerge`** · `packages/merge-queue/src/batch.ts:62-68` · interface · ×1 files · ×4 uses

```ts
export interface QueuedMerge
```

What a merge's queue marker says of it.

<a id="interface-Sharing"></a>

**`Sharing`** · `packages/merge-queue/src/batch.ts:48-59` · interface · ×1 files · ×0 uses

```ts
export interface Sharing
```

<a id="interface-isTestedInBatch"></a>

**`isTestedInBatch`** · `packages/merge-queue/src/batch.ts:104-113` · function · ×1 files · ×1 uses

```ts
export async function isTestedInBatch({ exec, cwd, queueDir, self, sharing, candidate }: Batch): Promise<boolean>
```

Whether a batch passed these checks on the files of the candidate, unchecked and dropped files aside.

<a id="interface-testBatch"></a>

**`testBatch`** · `packages/merge-queue/src/batch.ts:143-174` · function · ×1 files · ×1 uses

```ts
export async function testBatch<Run extends CheckRun>(
  batch: Batch,
  { waiting, run, status }: { waiting: readonly QueuedMerge[]; run: Checks<Run>["run"]; status: (text: string) => void },
): Promise<Run | null>
```

Tests `self` with the merges it can share a run with: the passed run, or null when `self` must test alone.
