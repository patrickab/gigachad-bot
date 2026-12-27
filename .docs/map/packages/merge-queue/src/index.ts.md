# `packages/merge-queue/src/index.ts`

merge-queue: how work lands on a branch of a git repository.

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
| [`BranchMove`](move.ts.md#interface-BranchMove) | re-export | ×0 | ×0 | from packages/merge-queue/src/move.ts | `packages/merge-queue/src/index.ts:12` |
| [`Candidate`](batch.ts.md#interface-Candidate) | re-export | ×0 | ×0 | from packages/merge-queue/src/batch.ts | `packages/merge-queue/src/index.ts:9` |
| [`CheckRun`](batch.ts.md#interface-CheckRun) | re-export | ×0 | ×0 | from packages/merge-queue/src/batch.ts | `packages/merge-queue/src/index.ts:9` |
| [`CheckSubject`](batch.ts.md#interface-CheckSubject) | re-export | ×0 | ×0 | from packages/merge-queue/src/batch.ts | `packages/merge-queue/src/index.ts:9` |
| [`CheckedOutIn`](move.ts.md#interface-CheckedOutIn) | re-export | ×0 | ×0 | from packages/merge-queue/src/move.ts | `packages/merge-queue/src/index.ts:12` |
| [`Checks`](batch.ts.md#interface-Checks) | re-export | ×0 | ×0 | from packages/merge-queue/src/batch.ts | `packages/merge-queue/src/index.ts:9` |
| [`CommandResult`](commands.ts.md#interface-CommandResult) | re-export | ×0 | ×0 | from packages/merge-queue/src/commands.ts | `packages/merge-queue/src/index.ts:10` |
| [`Commands`](commands.ts.md#interface-Commands) | re-export | ×0 | ×0 | from packages/merge-queue/src/commands.ts | `packages/merge-queue/src/index.ts:10` |
| [`Exec`](commands.ts.md#interface-Exec) | re-export | ×0 | ×0 | from packages/merge-queue/src/commands.ts | `packages/merge-queue/src/index.ts:10` |
| [`Landed`](queue.ts.md#interface-Landed) | re-export | ×0 | ×0 | from packages/merge-queue/src/queue.ts | `packages/merge-queue/src/index.ts:11` |
| [`MERGE_ATTEMPTS`](move.ts.md#interface-MERGE_ATTEMPTS) | re-export | ×0 | ×0 | from packages/merge-queue/src/move.ts | `packages/merge-queue/src/index.ts:12` |
| [`MergeRequest`](queue.ts.md#interface-MergeRequest) | re-export | ×0 | ×0 | from packages/merge-queue/src/queue.ts | `packages/merge-queue/src/index.ts:11` |
| [`MoveResult`](move.ts.md#interface-MoveResult) | re-export | ×0 | ×0 | from packages/merge-queue/src/move.ts | `packages/merge-queue/src/index.ts:12` |
| [`QueueResult`](queue.ts.md#interface-QueueResult) | re-export | ×0 | ×0 | from packages/merge-queue/src/queue.ts | `packages/merge-queue/src/index.ts:11` |
| [`Sharing`](batch.ts.md#interface-Sharing) | re-export | ×0 | ×0 | from packages/merge-queue/src/batch.ts | `packages/merge-queue/src/index.ts:9` |
| [`merge`](queue.ts.md#interface-merge) | re-export | ×0 | ×0 | from packages/merge-queue/src/queue.ts | `packages/merge-queue/src/index.ts:11` |
| [`moveBranch`](move.ts.md#interface-moveBranch) | re-export | ×0 | ×0 | from packages/merge-queue/src/move.ts | `packages/merge-queue/src/index.ts:12` |
| [`replaceHead`](move.ts.md#interface-replaceHead) | re-export | ×0 | ×0 | from packages/merge-queue/src/move.ts | `packages/merge-queue/src/index.ts:12` |
| [`runUnderMergeLock`](move.ts.md#interface-runUnderMergeLock) | re-export | ×0 | ×0 | from packages/merge-queue/src/move.ts | `packages/merge-queue/src/index.ts:12` |

<a id="interface-BranchMove"></a>

**`BranchMove`** · `packages/merge-queue/src/index.ts:12` · re-export · ×0 files · ×0 uses

Defined in [`packages/merge-queue/src/move.ts`](move.ts.md#interface-BranchMove)

<a id="interface-Candidate"></a>

**`Candidate`** · `packages/merge-queue/src/index.ts:9` · re-export · ×0 files · ×0 uses

Defined in [`packages/merge-queue/src/batch.ts`](batch.ts.md#interface-Candidate)

<a id="interface-CheckRun"></a>

**`CheckRun`** · `packages/merge-queue/src/index.ts:9` · re-export · ×0 files · ×0 uses

Defined in [`packages/merge-queue/src/batch.ts`](batch.ts.md#interface-CheckRun)

<a id="interface-CheckSubject"></a>

**`CheckSubject`** · `packages/merge-queue/src/index.ts:9` · re-export · ×0 files · ×0 uses

Defined in [`packages/merge-queue/src/batch.ts`](batch.ts.md#interface-CheckSubject)

<a id="interface-CheckedOutIn"></a>

**`CheckedOutIn`** · `packages/merge-queue/src/index.ts:12` · re-export · ×0 files · ×0 uses

Defined in [`packages/merge-queue/src/move.ts`](move.ts.md#interface-CheckedOutIn)

<a id="interface-Checks"></a>

**`Checks`** · `packages/merge-queue/src/index.ts:9` · re-export · ×0 files · ×0 uses

Defined in [`packages/merge-queue/src/batch.ts`](batch.ts.md#interface-Checks)

<a id="interface-CommandResult"></a>

**`CommandResult`** · `packages/merge-queue/src/index.ts:10` · re-export · ×0 files · ×0 uses

Defined in [`packages/merge-queue/src/commands.ts`](commands.ts.md#interface-CommandResult)

<a id="interface-Commands"></a>

**`Commands`** · `packages/merge-queue/src/index.ts:10` · re-export · ×0 files · ×0 uses

Defined in [`packages/merge-queue/src/commands.ts`](commands.ts.md#interface-Commands)

<a id="interface-Exec"></a>

**`Exec`** · `packages/merge-queue/src/index.ts:10` · re-export · ×0 files · ×0 uses

Defined in [`packages/merge-queue/src/commands.ts`](commands.ts.md#interface-Exec)

<a id="interface-Landed"></a>

**`Landed`** · `packages/merge-queue/src/index.ts:11` · re-export · ×0 files · ×0 uses

Defined in [`packages/merge-queue/src/queue.ts`](queue.ts.md#interface-Landed)

<a id="interface-MERGE_ATTEMPTS"></a>

**`MERGE_ATTEMPTS`** · `packages/merge-queue/src/index.ts:12` · re-export · ×0 files · ×0 uses

Defined in [`packages/merge-queue/src/move.ts`](move.ts.md#interface-MERGE_ATTEMPTS)

<a id="interface-MergeRequest"></a>

**`MergeRequest`** · `packages/merge-queue/src/index.ts:11` · re-export · ×0 files · ×0 uses

Defined in [`packages/merge-queue/src/queue.ts`](queue.ts.md#interface-MergeRequest)

<a id="interface-MoveResult"></a>

**`MoveResult`** · `packages/merge-queue/src/index.ts:12` · re-export · ×0 files · ×0 uses

Defined in [`packages/merge-queue/src/move.ts`](move.ts.md#interface-MoveResult)

<a id="interface-QueueResult"></a>

**`QueueResult`** · `packages/merge-queue/src/index.ts:11` · re-export · ×0 files · ×0 uses

Defined in [`packages/merge-queue/src/queue.ts`](queue.ts.md#interface-QueueResult)

<a id="interface-Sharing"></a>

**`Sharing`** · `packages/merge-queue/src/index.ts:9` · re-export · ×0 files · ×0 uses

Defined in [`packages/merge-queue/src/batch.ts`](batch.ts.md#interface-Sharing)

<a id="interface-merge"></a>

**`merge`** · `packages/merge-queue/src/index.ts:11` · re-export · ×0 files · ×0 uses

Defined in [`packages/merge-queue/src/queue.ts`](queue.ts.md#interface-merge)

<a id="interface-moveBranch"></a>

**`moveBranch`** · `packages/merge-queue/src/index.ts:12` · re-export · ×0 files · ×0 uses

Defined in [`packages/merge-queue/src/move.ts`](move.ts.md#interface-moveBranch)

<a id="interface-replaceHead"></a>

**`replaceHead`** · `packages/merge-queue/src/index.ts:12` · re-export · ×0 files · ×0 uses

Defined in [`packages/merge-queue/src/move.ts`](move.ts.md#interface-replaceHead)

<a id="interface-runUnderMergeLock"></a>

**`runUnderMergeLock`** · `packages/merge-queue/src/index.ts:12` · re-export · ×0 files · ×0 uses

Defined in [`packages/merge-queue/src/move.ts`](move.ts.md#interface-runUnderMergeLock)
