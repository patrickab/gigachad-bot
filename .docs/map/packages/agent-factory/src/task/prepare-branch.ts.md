# `packages/agent-factory/src/task/prepare-branch.ts`

Gets a task's branch ready to land: commits, squashes, brings in the target, and saves the work of dead tasks.

Merges, upstream syncs and wave landings go through it, and the pool of agent work folders uses it before it reuses the folder of a dead task.

Consumes:
- Git helpers, the task record from its session log, and the protected paths of the repository's factory config

Provides:
- Commit and squash of a task branch onto its base, excluding protected paths
- Target integration that answers the conflicting files, by rebase, or by merge for waves, plans and branches with merge commits
- Saving a dead task's work before its folder is reset, and removal of a wave's added acceptance tests
- The scratch folder of a coder, which git ignores

Invariants:
- No step leaves a checkout half merged; uncommitted changes that do not apply back reset the branch to before with them restored, and a rebase that cannot be aborted throws
- A branch whose commits others hold is merged, never rebased, or resolved conflicts would return
- A failed save of a dead task's work throws, so the folder is kept

State:
- Work that cannot be committed is kept under `refs/factory/tasks/<task id>/unsaved/<commit>`

Facts:
- A rebase from a stack commit (an upstream task's work) replays only the task's own commits
- A stacked branch with merge commits that already holds the target still gets the stack's changes the target lacks taken out
- A rebase that stopped although git's rerere resolved every conflict is continued
- A conflict task is squashed onto the target commit its branch holds, not onto the commit with conflict markers
- Commits here skip hooks (`--no-verify`)

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/agents/prompts.ts`](../agents/prompts.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](../agents/scouts.ts.md)
- [`packages/agent-factory/src/base/config.ts`](../base/config.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pool/pi-slots-folder.ts`](../pool/pi-slots-folder.ts.md)
- [`packages/agent-factory/src/pool/pi-slots.ts`](../pool/pi-slots.ts.md)
- [`packages/agent-factory/src/task/session-inbox.ts`](session-inbox.ts.md)
- [`packages/agent-factory/src/task/state.ts`](state.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](tasks.ts.md)

## Imported by

- [`packages/agent-factory/src/central-worktree/fork.ts`](../central-worktree/fork.ts.md)
- [`packages/agent-factory/src/cli.ts`](../cli.ts.md)
- [`packages/agent-factory/src/task/merge.ts`](merge.ts.md)
- [`packages/agent-factory/src/task/ops.ts`](ops.ts.md)
- [`packages/agent-factory/src/task/runner.ts`](runner.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](thread-task.ts.md)
- [`packages/agent-factory/src/task/upstream.ts`](upstream.ts.md)
- [`packages/agent-factory/src/wave/review-preview.ts`](../wave/review-preview.ts.md)
- [`packages/agent-factory/src/wave/wave-process.ts`](../wave/wave-process.ts.md)
- [`packages/agent-factory/src/wave/wave-review.ts`](../wave/wave-review.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`saveDeadTaskWork`](#interface-saveDeadTaskWork) | function | ×7 | ×7 | Saves a dead task holder's work before the pool resets or removes its folder: committed on its branch (contract… | `packages/agent-factory/src/task/prepare-branch.ts:113-126` |
| [`MergedTask`](#interface-MergedTask) | type | ×2 | ×2 | A task as a merge takes it, also a wave or a plan landing: its agents play no part in a merge. | `packages/agent-factory/src/task/prepare-branch.ts:43` |
| [`integrateTarget`](#interface-integrateTarget) | function | ×2 | ×2 | Brings the target into the branch of `root`; the conflicting files, else null. | `packages/agent-factory/src/task/prepare-branch.ts:166-185` |
| [`prepareTaskBranch`](#interface-prepareTaskBranch) | function | ×2 | ×2 | Commits the task worktree (`commitWorktree`) and squashes its branch onto its base (`squashOntoBase`). | `packages/agent-factory/src/task/prepare-branch.ts:53-56` |
| [`commitRestingWork`](#interface-commitRestingWork) | function | ×1 | ×1 | Commits a stopped task's work in `root` on its branch, but its protected paths. Null when committed or nothing to… | `packages/agent-factory/src/task/prepare-branch.ts:62-71` |
| [`createScratchFolder`](#interface-createScratchFolder) | function | ×1 | ×1 | Creates the worktree's scratch folder; its own `.gitignore` ignores everything in it, so no shared git setting changes. | `packages/agent-factory/src/task/prepare-branch.ts:46-50` |
| [`deleteAcceptanceTests`](#interface-deleteAcceptanceTests) | function | ×1 | ×1 | Commit the removal of those `acceptanceTests` that `onto..HEAD` added (they prove the wave, they do not stay); the new… | `packages/agent-factory/src/task/prepare-branch.ts:259-267` |
| [`rebaseWorktree`](#interface-rebaseWorktree) | function | ×1 | ×1 | Rebases the branch of `root` onto `mainBranch`. A conflicting rebase is aborted with `cleanup` and its conflicting… | `packages/agent-factory/src/task/prepare-branch.ts:133-155` |
| [`squashOntoBase`](#interface-squashOntoBase) | function | ×1 | ×1 | Makes the task branch one commit on top of its base (`taskBase`), of the tree it holds now. A rebase then conflicts… | `packages/agent-factory/src/task/prepare-branch.ts:233-242` |

<a id="interface-saveDeadTaskWork"></a>

**`saveDeadTaskWork`** · `packages/agent-factory/src/task/prepare-branch.ts:113-126` · function · ×7 files · ×7 uses

```ts
export async function saveDeadTaskWork(slot: PiSlot, deadHolder: SlotOwner): Promise<void>
```

Saves a dead task holder's work before the pool resets or removes its folder: committed on its branch (contract
task-branch), or kept under a ref (`keepUnsavedWork`) when there is a reason not to commit. Throws, so the folder is
kept, when the commit or the keeping fails.

<a id="interface-MergedTask"></a>

**`MergedTask`** · `packages/agent-factory/src/task/prepare-branch.ts:43` · type · ×2 files · ×2 uses

```ts
export type MergedTask
```

A task as a merge takes it, also a wave or a plan landing: its agents play no part in a merge.

<a id="interface-integrateTarget"></a>

**`integrateTarget`** · `packages/agent-factory/src/task/prepare-branch.ts:166-185` · function · ×2 files · ×2 uses

```ts
export async function integrateTarget(exec: Exec, cleanup: Exec, root: string, task: MergedTask, keepCommits = false): Promise<string[] | null>
```

Brings the target into the branch of `root`; the conflicting files, else null.
- A branch holding the target stays as it is
- One whose commits others hold (`keepCommits`: a wave, a plan) or with merge commits of its own gets the target merged in
- Any other is rebased; from a stack commit only its own commits replay
- A stacked branch with merge commits holds the predecessors' changes as they were when it started, not as they
  landed: its merge takes out what the target does not hold of them, also when the branch holds the target already
  (`withoutStackLeftovers`)

<a id="interface-prepareTaskBranch"></a>

**`prepareTaskBranch`** · `packages/agent-factory/src/task/prepare-branch.ts:53-56` · function · ×2 files · ×2 uses

```ts
export async function prepareTaskBranch(exec: Exec, root: string, task: MergedTask, protectedGlobs: string[], message = task.title): Promise<void>
```

Commits the task worktree (`commitWorktree`) and squashes its branch onto its base (`squashOntoBase`).

<a id="interface-commitRestingWork"></a>

**`commitRestingWork`** · `packages/agent-factory/src/task/prepare-branch.ts:62-71` · function · ×1 files · ×1 uses

```ts
export async function commitRestingWork(exec: Exec, root: string, task: MergedTask): Promise<string | null>
```

Commits a stopped task's work in `root` on its branch, but its protected paths. Null when committed or nothing to
commit; the reason, and no commit, when the checkout is not ready: what becomes of its work is the caller's to say.

<a id="interface-createScratchFolder"></a>

**`createScratchFolder`** · `packages/agent-factory/src/task/prepare-branch.ts:46-50` · function · ×1 files · ×1 uses

```ts
export async function createScratchFolder(worktree: string): Promise<void>
```

Creates the worktree's scratch folder; its own `.gitignore` ignores everything in it, so no shared git setting changes.

<a id="interface-deleteAcceptanceTests"></a>

**`deleteAcceptanceTests`** · `packages/agent-factory/src/task/prepare-branch.ts:259-267` · function · ×1 files · ×1 uses

```ts
export async function deleteAcceptanceTests(exec: Exec, root: string, onto: string, acceptanceTests: readonly string[]): Promise<string>
```

Commit the removal of those `acceptanceTests` that `onto..HEAD` added (they prove the wave, they do not stay); the new HEAD.

<a id="interface-rebaseWorktree"></a>

**`rebaseWorktree`** · `packages/agent-factory/src/task/prepare-branch.ts:133-155` · function · ×1 files · ×1 uses

```ts
export async function rebaseWorktree(exec: Exec, cleanup: Exec, root: string, mainBranch: string, stack: string | null = null): Promise<string[] | null>
```

Rebases the branch of `root` onto `mainBranch`. A conflicting rebase is aborted with `cleanup` and its conflicting
files returned, else null. Any other failure throws. `--autostash` carries what is not committed (protected paths)
over the rebase; when it does not apply back, the branch is reset to its commit before with them restored, and throws.

<a id="interface-squashOntoBase"></a>

**`squashOntoBase`** · `packages/agent-factory/src/task/prepare-branch.ts:233-242` · function · ×1 files · ×1 uses

```ts
export async function squashOntoBase(exec: Exec, root: string, task: MergedTask, message: string): Promise<void>
```

Makes the task branch one commit on top of its base (`taskBase`), of the tree it holds now. A rebase then conflicts
only on what the task changes in net, and a merge of the main branch the coder made is folded in. A stack commit stays
the base also after such a merge: the rebase off it is what leaves the stack's changes behind. A conflict task's
commit sits on the target commit its branch holds: on the one with the markers, it would conflict with every target.
