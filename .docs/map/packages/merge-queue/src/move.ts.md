# `packages/merge-queue/src/move.ts`

Moves a branch by compare and swap under the repository's merge lock, without a turn in any queue.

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
| [`CheckedOutIn`](#interface-CheckedOutIn) | type | ×2 | ×1 | Where the moved branch is checked out: the primary checkout, another worktree, nowhere. | `packages/merge-queue/src/move.ts:47` |
| [`MERGE_ATTEMPTS`](#interface-MERGE_ATTEMPTS) | constant | ×2 | ×1 | How often a merge is tried, and how often a caller of `moveBranch` should read again after `target_moved`. | `packages/merge-queue/src/move.ts:12` |
| [`MoveResult`](#interface-MoveResult) | type | ×2 | ×1 |  | `packages/merge-queue/src/move.ts:49-53` |
| [`moveBranch`](#interface-moveBranch) | function | ×2 | ×1 |  | `packages/merge-queue/src/move.ts:93-100` |
| [`BranchMove`](#interface-BranchMove) | interface | ×1 | ×0 |  | `packages/merge-queue/src/move.ts:33-44` |
| [`replaceHead`](#interface-replaceHead) | function | ×1 | ×0 | Replaces the HEAD commit `from` of the checkout `cwd` by `to`, under the merge lock. | `packages/merge-queue/src/move.ts:103-107` |
| [`runUnderMergeLock`](#interface-runUnderMergeLock) | function | ×1 | ×0 | Runs `argv` in `cwd` under the repository's merge lock, for a caller that moves a branch in its own way. | `packages/merge-queue/src/move.ts:76-78` |

<a id="interface-CheckedOutIn"></a>

**`CheckedOutIn`** · `packages/merge-queue/src/move.ts:47` · type · ×2 files · ×1 uses

```ts
export type CheckedOutIn
```

Where the moved branch is checked out: the primary checkout, another worktree, nowhere.

<a id="interface-MERGE_ATTEMPTS"></a>

**`MERGE_ATTEMPTS`** · `packages/merge-queue/src/move.ts:12` · constant · ×2 files · ×1 uses

```ts
export const MERGE_ATTEMPTS
```

How often a merge is tried, and how often a caller of `moveBranch` should read again after `target_moved`.

<a id="interface-MoveResult"></a>

**`MoveResult`** · `packages/merge-queue/src/move.ts:49-53` · type · ×2 files · ×1 uses

```ts
export type MoveResult
```

<a id="interface-moveBranch"></a>

**`moveBranch`** · `packages/merge-queue/src/move.ts:93-100` · function · ×2 files · ×1 uses

```ts
export async function moveBranch(move: BranchMove): Promise<MoveResult>
```

<a id="interface-BranchMove"></a>

**`BranchMove`** · `packages/merge-queue/src/move.ts:33-44` · interface · ×1 files · ×0 uses

```ts
export interface BranchMove extends Commands
```

<a id="interface-replaceHead"></a>

**`replaceHead`** · `packages/merge-queue/src/move.ts:103-107` · function · ×1 files · ×0 uses

```ts
export async function replaceHead(input: Commands & { cwd: string; from: string; to: string }): Promise<{ kind: "replaced" } | { kind: "refused"; output: string }>
```

Replaces the HEAD commit `from` of the checkout `cwd` by `to`, under the merge lock.

<a id="interface-runUnderMergeLock"></a>

**`runUnderMergeLock`** · `packages/merge-queue/src/move.ts:76-78` · function · ×1 files · ×0 uses

```ts
export async function runUnderMergeLock(run: LockedRun, argv: string[]): Promise<CommandResult>
```

Runs `argv` in `cwd` under the repository's merge lock, for a caller that moves a branch in its own way.
