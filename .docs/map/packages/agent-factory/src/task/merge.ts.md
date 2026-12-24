# `packages/agent-factory/src/task/merge.ts`

The merge step of a passed task or wave: commit, bring the target in, merge gates, then the target's guarded move…

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/agents/agent-runs.ts`](../agents/agent-runs.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/config.ts`](../base/config.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pool/pi-slots.ts`](../pool/pi-slots.ts.md)
- [`packages/agent-factory/src/pool/pool.ts`](../pool/pool.ts.md)
- [`packages/agent-factory/src/task/commitmsg.ts`](commitmsg.ts.md)
- [`packages/agent-factory/src/task/gates.ts`](gates.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](launch.ts.md)
- [`packages/agent-factory/src/task/map-gaps.ts`](map-gaps.ts.md)
- [`packages/agent-factory/src/task/session-inbox.ts`](session-inbox.ts.md)
- [`packages/agent-factory/src/task/state.ts`](state.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](tasks.ts.md)

## Imported by

- [`packages/agent-factory/src/agents/scout-runner.ts`](../agents/scout-runner.ts.md)
- [`packages/agent-factory/src/plan/architect.ts`](../plan/architect.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](../plan/plan-landing.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](../plan/plan-store.ts.md)
- [`packages/agent-factory/src/task/ops.ts`](ops.ts.md)
- [`packages/agent-factory/src/task/pipeline.ts`](pipeline.ts.md)
- [`packages/agent-factory/src/task/runner.ts`](runner.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](../wave/review-each.ts.md)
- [`packages/agent-factory/src/wave/wave-process.ts`](../wave/wave-process.ts.md)
- [`packages/agent-factory/src/wave/wave-review.ts`](../wave/wave-review.ts.md)
- [`packages/agent-factory/src/workspace/workspace-land.ts`](../workspace/workspace-land.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review-runner.ts`](../workspace/workspace-review-runner.ts.md)
- [`packages/agent-factory/src/workspace/workspaces.ts`](../workspace/workspaces.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`saveDeadTaskWork`](#interface-saveDeadTaskWork) | function | ×9 | ×9 | Commits a dead task holder's work on its branch (contract task-branch) before the pool resets or removes its folder. A… | `packages/agent-factory/src/task/merge.ts:207-222` |
| [`mergeTask`](#interface-mergeTask) | function | ×4 | ×4 |  | `packages/agent-factory/src/task/merge.ts:664-671` |
| [`FailedGateRun`](#interface-FailedGateRun) | type | ×2 | ×2 | The gate run of a failed merge gate: its `failing` step is set. | `packages/agent-factory/src/task/merge.ts:149` |
| [`MergeResult`](#interface-MergeResult) | type | ×2 | ×2 | How a merge ended. `merged`: the main branch is at the task's commit (`merge.ok`). `failed`: nothing was merged, the… | `packages/agent-factory/src/task/merge.ts:162-169` |
| [`MergedTask`](#interface-MergedTask) | type | ×2 | ×2 | A task as `mergeTask` takes it, also a wave or a plan landing: its agents play no part in a merge. | `packages/agent-factory/src/task/merge.ts:67` |
| [`moveBranch`](#interface-moveBranch) | function | ×2 | ×2 | Moves `branch` to `commit` under the merge lock (`MOVE_TARGET_SCRIPT`); exit `TARGET_MOVED_EXIT` when the branch moved… | `packages/agent-factory/src/task/merge.ts:647-662` |
| [`rebaseWorktree`](#interface-rebaseWorktree) | function | ×2 | ×2 | Rebases the branch of `root` onto `mainBranch`. A conflicting rebase is aborted with `cleanup` and its conflicting… | `packages/agent-factory/src/task/merge.ts:229-251` |
| [`CHECKOUT_RESET_EXIT`](#interface-CHECKOUT_RESET_EXIT) | constant | ×1 | ×1 | Exit code of `move-target.sh` when the checkout's uncommitted changes did not apply back: it was reset, nothing moved. | `packages/agent-factory/src/task/merge.ts:82` |
| [`MERGE_ATTEMPTS`](#interface-MERGE_ATTEMPTS) | constant | ×1 | ×1 | How often a merge rebases again after the main branch moved during its merge gates. | `packages/agent-factory/src/task/merge.ts:84` |
| [`MergeOutcome`](#interface-MergeOutcome) | interface | ×1 | ×1 |  | `packages/agent-factory/src/task/merge.ts:171-174` |
| [`MergeRecord`](#interface-MergeRecord) | type | ×1 | ×2 | Whose merge it is: its gate runs' record, and the task's id for its merge fact (null: no merge fact, a wave or plan… | `packages/agent-factory/src/task/merge.ts:89` |
| [`SquashLanding`](#interface-SquashLanding) | interface | ×1 | ×1 |  | `packages/agent-factory/src/task/merge.ts:141-146` |
| [`TARGET_MOVED_EXIT`](#interface-TARGET_MOVED_EXIT) | constant | ×1 | ×1 | Exit code of `move-target.sh` when the branch moved past the base of the commit it was to move to: read again and retry. | `packages/agent-factory/src/task/merge.ts:80` |
| [`commitRestingWork`](#interface-commitRestingWork) | function | ×1 | ×1 | Commits a stopped task's work in `root` on its branch, but its protected paths. Null when committed or nothing to… | `packages/agent-factory/src/task/merge.ts:192-201` |
| [`mergeCommit`](#interface-mergeCommit) | function | ×1 | ×1 | The commit merging `theirs` into `ours` (first parent `ours`), built without a worktree; null with the conflicting… | `packages/agent-factory/src/task/merge.ts:254-259` |
| [`prepareTaskBranch`](#interface-prepareTaskBranch) | function | ×1 | ×1 | Commits the task's worktree (`commitWorktree`) and squashes its branch onto its base (`squashOntoBase`). | `packages/agent-factory/src/task/merge.ts:183-186` |
| [`squashSubjects`](#interface-squashSubjects) | function | ×1 | ×1 | The subjects a squash lists: `onto..head` oldest first, without merges and stack commits (a conflict task's replaced… | `packages/agent-factory/src/task/merge.ts:338-341` |
| [`MergeInput`](#interface-MergeInput) | interface | ×0 | ×0 |  | `packages/agent-factory/src/task/merge.ts:91-139` |
| [`squashCommit`](#interface-squashCommit) | function | ×0 | ×0 | The commit a squash lands for the gated `head` on `onto` (`MergeInput.squash`): `ref` set to `head`, then one commit of… | `packages/agent-factory/src/task/merge.ts:348-362` |

<a id="interface-saveDeadTaskWork"></a>

**`saveDeadTaskWork`** · `packages/agent-factory/src/task/merge.ts:207-222` · function · ×9 files · ×9 uses

```ts
export async function saveDeadTaskWork(slot: PiSlot, deadHolder: SlotOwner): Promise<void>
```

Commits a dead task holder's work on its branch (contract task-branch) before the pool resets or removes its folder.
A missing task, session or entry, or a checkout not ready, is logged and the changes stay uncommitted.

<a id="interface-mergeTask"></a>

**`mergeTask`** · `packages/agent-factory/src/task/merge.ts:664-671` · function · ×4 files · ×4 uses

```ts
export async function mergeTask(input: MergeInput): Promise<MergeOutcome>
```

<a id="interface-FailedGateRun"></a>

**`FailedGateRun`** · `packages/agent-factory/src/task/merge.ts:149` · type · ×2 files · ×2 uses

```ts
export type FailedGateRun
```

The gate run of a failed merge gate: its `failing` step is set.

<a id="interface-MergeResult"></a>

**`MergeResult`** · `packages/agent-factory/src/task/merge.ts:162-169` · type · ×2 files · ×2 uses

```ts
export type MergeResult
```

How a merge ended. `merged`: the main branch is at the task's commit (`merge.ok`). `failed`: nothing was merged, the
`factory-merge` data says why. `conflict`: bringing the main branch in (`integrateTarget`) conflicted on `files` and was aborted.
`gate_failed`: a merge gate failed on the rebased branch. `stale_notes`: files of the rebased change whose note is
stale (`staleNotes`), never for an `asIs` branch. `dirty`: an `asIs` worktree held more than HEAD's
tree before its merge, or its tracked files differ from HEAD after its merge gates, which then passed on a tree the
target would not get. Nothing was merged after any of these. A `failed` move that collided with the target checkout's
uncommitted changes names their files (`checkoutCollides`); that checkout is as it was. One whose target moved on each
attempt is marked `movedEveryAttempt`. `conflict_markers`: the
change's added lines hold a merge's conflict markers in `files`.

<a id="interface-MergedTask"></a>

**`MergedTask`** · `packages/agent-factory/src/task/merge.ts:67` · type · ×2 files · ×2 uses

```ts
export type MergedTask
```

A task as `mergeTask` takes it, also a wave or a plan landing: its agents play no part in a merge.

<a id="interface-moveBranch"></a>

**`moveBranch`** · `packages/agent-factory/src/task/merge.ts:647-662` · function · ×2 files · ×2 uses

```ts
export async function moveBranch(move: BranchMove): Promise<CommandResult>
```

Moves `branch` to `commit` under the merge lock (`MOVE_TARGET_SCRIPT`); exit `TARGET_MOVED_EXIT` when the branch
moved meanwhile, `CHECKOUT_RESET_EXIT` when its checkout's uncommitted changes conflict with it, nothing moved. Each
try takes the lock or gives up at once. The update is not killed by a cancel: a fast-forward cut in half leaves the
branch's checkout partly updated. The wait between tries is, and a lock that stays taken ends in a timeout.

<a id="interface-rebaseWorktree"></a>

**`rebaseWorktree`** · `packages/agent-factory/src/task/merge.ts:229-251` · function · ×2 files · ×2 uses

```ts
export async function rebaseWorktree(exec: Exec, cleanup: Exec, root: string, mainBranch: string, stack: string | null = null): Promise<string[] | null>
```

Rebases the branch of `root` onto `mainBranch`. A conflicting rebase is aborted with `cleanup` and its conflicting
files returned, else null. Any other failure throws. `--autostash` carries what is not committed (protected paths)
over the rebase; when it does not apply back, the branch is reset to its commit before with them restored, and throws.

<a id="interface-CHECKOUT_RESET_EXIT"></a>

**`CHECKOUT_RESET_EXIT`** · `packages/agent-factory/src/task/merge.ts:82` · constant · ×1 files · ×1 uses

```ts
export const CHECKOUT_RESET_EXIT
```

Exit code of `move-target.sh` when the checkout's uncommitted changes did not apply back: it was reset, nothing moved.

<a id="interface-MERGE_ATTEMPTS"></a>

**`MERGE_ATTEMPTS`** · `packages/agent-factory/src/task/merge.ts:84` · constant · ×1 files · ×1 uses

```ts
export const MERGE_ATTEMPTS
```

How often a merge rebases again after the main branch moved during its merge gates.

<a id="interface-MergeOutcome"></a>

**`MergeOutcome`** · `packages/agent-factory/src/task/merge.ts:171-174` · interface · ×1 files · ×1 uses

```ts
export interface MergeOutcome
```

<a id="interface-MergeRecord"></a>

**`MergeRecord`** · `packages/agent-factory/src/task/merge.ts:89` · type · ×1 files · ×2 uses

```ts
export type MergeRecord
```

Whose merge it is: its gate runs' record, and the task's id for its merge fact (null: no merge fact, a wave or plan landing).

<a id="interface-SquashLanding"></a>

**`SquashLanding`** · `packages/agent-factory/src/task/merge.ts:141-146` · interface · ×1 files · ×1 uses

```ts
export interface SquashLanding
```

<a id="interface-TARGET_MOVED_EXIT"></a>

**`TARGET_MOVED_EXIT`** · `packages/agent-factory/src/task/merge.ts:80` · constant · ×1 files · ×1 uses

```ts
export const TARGET_MOVED_EXIT
```

Exit code of `move-target.sh` when the branch moved past the base of the commit it was to move to: read again and retry.

<a id="interface-commitRestingWork"></a>

**`commitRestingWork`** · `packages/agent-factory/src/task/merge.ts:192-201` · function · ×1 files · ×1 uses

```ts
export async function commitRestingWork(exec: Exec, root: string, task: MergedTask): Promise<string | null>
```

Commits a stopped task's work in `root` on its branch, but its protected paths. Null when committed or nothing to
commit; the reason, and no commit, when the checkout is not ready: such a folder is left for the next run.

<a id="interface-mergeCommit"></a>

**`mergeCommit`** · `packages/agent-factory/src/task/merge.ts:254-259` · function · ×1 files · ×1 uses

```ts
export async function mergeCommit(exec: Exec, cwd: string, ours: string, theirs: string, message: string): Promise<{ commit: string | null; conflicts: string[] }>
```

The commit merging `theirs` into `ours` (first parent `ours`), built without a worktree; null with the conflicting paths.

<a id="interface-prepareTaskBranch"></a>

**`prepareTaskBranch`** · `packages/agent-factory/src/task/merge.ts:183-186` · function · ×1 files · ×1 uses

```ts
export async function prepareTaskBranch(exec: Exec, root: string, task: MergedTask, protectedGlobs: string[], message = task.title): Promise<void>
```

Commits the task's worktree (`commitWorktree`) and squashes its branch onto its base (`squashOntoBase`).

<a id="interface-squashSubjects"></a>

**`squashSubjects`** · `packages/agent-factory/src/task/merge.ts:338-341` · function · ×1 files · ×1 uses

```ts
export async function squashSubjects(exec: Exec, root: string, onto: string, head: string): Promise<string[]>
```

The subjects a squash lists: `onto..head` oldest first, without merges and stack commits (a conflict task's replaced head sits on one).

<a id="interface-MergeInput"></a>

**`MergeInput`** · `packages/agent-factory/src/task/merge.ts:91-139` · interface · ×0 files · ×0 uses

```ts
export interface MergeInput
```

<a id="interface-squashCommit"></a>

**`squashCommit`** · `packages/agent-factory/src/task/merge.ts:348-362` · function · ×0 files · ×0 uses

```ts
export async function squashCommit(exec: Exec, root: string, head: string, onto: string, squash: SquashLanding): Promise<string>
```

The commit a squash lands for the gated `head` on `onto` (`MergeInput.squash`): `ref` set to `head`, then
one commit of `head`'s tree on `onto`. `head` itself when it is one commit on `onto` or `onto` (then no ref is set).
Never on the target's tip of now: a target that moved during the gates fails the move (`TARGET_MOVED_EXIT`).
