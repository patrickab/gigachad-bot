# `packages/merge-queue/src/index.ts`

Public import of the merge queue: merging through the queue, moving a branch directly and their types.
Entry: Public API of merge-queue

Consumes:
- The queue, the batch types, the branch moves and the command types of this package

Provides:
- What code outside the package may import from merge-queue

## Directory

- [`packages/merge-queue/src/`](../src.md)

## Imports

- [`packages/merge-queue/src/batch.ts`](batch.ts.md)
- [`packages/merge-queue/src/commands.ts`](commands.ts.md)
- [`packages/merge-queue/src/move.ts`](move.ts.md)
- [`packages/merge-queue/src/queue.ts`](queue.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BranchMove`](move.ts.md#interface-BranchMove) | re-export | ×0 | ×0 | from packages/merge-queue/src/move.ts | `packages/merge-queue/src/index.ts:5` |
| [`Candidate`](batch.ts.md#interface-Candidate) | re-export | ×0 | ×0 | from packages/merge-queue/src/batch.ts | `packages/merge-queue/src/index.ts:2` |
| [`CheckRun`](batch.ts.md#interface-CheckRun) | re-export | ×0 | ×0 | from packages/merge-queue/src/batch.ts | `packages/merge-queue/src/index.ts:2` |
| [`CheckSubject`](batch.ts.md#interface-CheckSubject) | re-export | ×0 | ×0 | from packages/merge-queue/src/batch.ts | `packages/merge-queue/src/index.ts:2` |
| [`CheckedOutIn`](move.ts.md#interface-CheckedOutIn) | re-export | ×0 | ×0 | from packages/merge-queue/src/move.ts | `packages/merge-queue/src/index.ts:5` |
| [`Checks`](batch.ts.md#interface-Checks) | re-export | ×0 | ×0 | from packages/merge-queue/src/batch.ts | `packages/merge-queue/src/index.ts:2` |
| [`CommandResult`](commands.ts.md#interface-CommandResult) | re-export | ×0 | ×0 | from packages/merge-queue/src/commands.ts | `packages/merge-queue/src/index.ts:3` |
| [`Commands`](commands.ts.md#interface-Commands) | re-export | ×0 | ×0 | from packages/merge-queue/src/commands.ts | `packages/merge-queue/src/index.ts:3` |
| [`Exec`](commands.ts.md#interface-Exec) | re-export | ×0 | ×0 | from packages/merge-queue/src/commands.ts | `packages/merge-queue/src/index.ts:3` |
| [`Landed`](queue.ts.md#interface-Landed) | re-export | ×0 | ×0 | from packages/merge-queue/src/queue.ts | `packages/merge-queue/src/index.ts:4` |
| [`MERGE_ATTEMPTS`](move.ts.md#interface-MERGE_ATTEMPTS) | re-export | ×0 | ×0 | from packages/merge-queue/src/move.ts | `packages/merge-queue/src/index.ts:5` |
| [`MergeRequest`](queue.ts.md#interface-MergeRequest) | re-export | ×0 | ×0 | from packages/merge-queue/src/queue.ts | `packages/merge-queue/src/index.ts:4` |
| [`MoveResult`](move.ts.md#interface-MoveResult) | re-export | ×0 | ×0 | from packages/merge-queue/src/move.ts | `packages/merge-queue/src/index.ts:5` |
| [`QueueResult`](queue.ts.md#interface-QueueResult) | re-export | ×0 | ×0 | from packages/merge-queue/src/queue.ts | `packages/merge-queue/src/index.ts:4` |
| [`Sharing`](batch.ts.md#interface-Sharing) | re-export | ×0 | ×0 | from packages/merge-queue/src/batch.ts | `packages/merge-queue/src/index.ts:2` |
| [`merge`](queue.ts.md#interface-merge) | re-export | ×0 | ×0 | from packages/merge-queue/src/queue.ts | `packages/merge-queue/src/index.ts:4` |
| [`moveBranch`](move.ts.md#interface-moveBranch) | re-export | ×0 | ×0 | from packages/merge-queue/src/move.ts | `packages/merge-queue/src/index.ts:5` |
| [`replaceHead`](move.ts.md#interface-replaceHead) | re-export | ×0 | ×0 | from packages/merge-queue/src/move.ts | `packages/merge-queue/src/index.ts:5` |
| [`runUnderMergeLock`](move.ts.md#interface-runUnderMergeLock) | re-export | ×0 | ×0 | from packages/merge-queue/src/move.ts | `packages/merge-queue/src/index.ts:5` |

<a id="interface-BranchMove"></a>

**`BranchMove`** · `packages/merge-queue/src/index.ts:5` · re-export · ×0 files · ×0 uses

Defined in [`packages/merge-queue/src/move.ts`](move.ts.md#interface-BranchMove)

<a id="interface-Candidate"></a>

**`Candidate`** · `packages/merge-queue/src/index.ts:2` · re-export · ×0 files · ×0 uses

Defined in [`packages/merge-queue/src/batch.ts`](batch.ts.md#interface-Candidate)

<a id="interface-CheckRun"></a>

**`CheckRun`** · `packages/merge-queue/src/index.ts:2` · re-export · ×0 files · ×0 uses

Defined in [`packages/merge-queue/src/batch.ts`](batch.ts.md#interface-CheckRun)

<a id="interface-CheckSubject"></a>

**`CheckSubject`** · `packages/merge-queue/src/index.ts:2` · re-export · ×0 files · ×0 uses

Defined in [`packages/merge-queue/src/batch.ts`](batch.ts.md#interface-CheckSubject)

<a id="interface-CheckedOutIn"></a>

**`CheckedOutIn`** · `packages/merge-queue/src/index.ts:5` · re-export · ×0 files · ×0 uses

Defined in [`packages/merge-queue/src/move.ts`](move.ts.md#interface-CheckedOutIn)

<a id="interface-Checks"></a>

**`Checks`** · `packages/merge-queue/src/index.ts:2` · re-export · ×0 files · ×0 uses

Defined in [`packages/merge-queue/src/batch.ts`](batch.ts.md#interface-Checks)

<a id="interface-CommandResult"></a>

**`CommandResult`** · `packages/merge-queue/src/index.ts:3` · re-export · ×0 files · ×0 uses

Defined in [`packages/merge-queue/src/commands.ts`](commands.ts.md#interface-CommandResult)

<a id="interface-Commands"></a>

**`Commands`** · `packages/merge-queue/src/index.ts:3` · re-export · ×0 files · ×0 uses

Defined in [`packages/merge-queue/src/commands.ts`](commands.ts.md#interface-Commands)

<a id="interface-Exec"></a>

**`Exec`** · `packages/merge-queue/src/index.ts:3` · re-export · ×0 files · ×0 uses

Defined in [`packages/merge-queue/src/commands.ts`](commands.ts.md#interface-Exec)

<a id="interface-Landed"></a>

**`Landed`** · `packages/merge-queue/src/index.ts:4` · re-export · ×0 files · ×0 uses

Defined in [`packages/merge-queue/src/queue.ts`](queue.ts.md#interface-Landed)

<a id="interface-MERGE_ATTEMPTS"></a>

**`MERGE_ATTEMPTS`** · `packages/merge-queue/src/index.ts:5` · re-export · ×0 files · ×0 uses

Defined in [`packages/merge-queue/src/move.ts`](move.ts.md#interface-MERGE_ATTEMPTS)

<a id="interface-MergeRequest"></a>

**`MergeRequest`** · `packages/merge-queue/src/index.ts:4` · re-export · ×0 files · ×0 uses

Defined in [`packages/merge-queue/src/queue.ts`](queue.ts.md#interface-MergeRequest)

<a id="interface-MoveResult"></a>

**`MoveResult`** · `packages/merge-queue/src/index.ts:5` · re-export · ×0 files · ×0 uses

Defined in [`packages/merge-queue/src/move.ts`](move.ts.md#interface-MoveResult)

<a id="interface-QueueResult"></a>

**`QueueResult`** · `packages/merge-queue/src/index.ts:4` · re-export · ×0 files · ×0 uses

Defined in [`packages/merge-queue/src/queue.ts`](queue.ts.md#interface-QueueResult)

<a id="interface-Sharing"></a>

**`Sharing`** · `packages/merge-queue/src/index.ts:2` · re-export · ×0 files · ×0 uses

Defined in [`packages/merge-queue/src/batch.ts`](batch.ts.md#interface-Sharing)

<a id="interface-merge"></a>

**`merge`** · `packages/merge-queue/src/index.ts:4` · re-export · ×0 files · ×0 uses

Defined in [`packages/merge-queue/src/queue.ts`](queue.ts.md#interface-merge)

<a id="interface-moveBranch"></a>

**`moveBranch`** · `packages/merge-queue/src/index.ts:5` · re-export · ×0 files · ×0 uses

Defined in [`packages/merge-queue/src/move.ts`](move.ts.md#interface-moveBranch)

<a id="interface-replaceHead"></a>

**`replaceHead`** · `packages/merge-queue/src/index.ts:5` · re-export · ×0 files · ×0 uses

Defined in [`packages/merge-queue/src/move.ts`](move.ts.md#interface-replaceHead)

<a id="interface-runUnderMergeLock"></a>

**`runUnderMergeLock`** · `packages/merge-queue/src/index.ts:5` · re-export · ×0 files · ×0 uses

Defined in [`packages/merge-queue/src/move.ts`](move.ts.md#interface-runUnderMergeLock)
