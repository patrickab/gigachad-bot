# `packages/merge-queue/src/batch.ts`

Lets queued merges share one check run: the next in line are tested as one stack and each still lands in its own turn.…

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
