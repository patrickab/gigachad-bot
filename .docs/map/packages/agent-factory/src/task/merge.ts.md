# `packages/agent-factory/src/task/merge.ts`

Merges finished work into its target branch: commit, bring the target in, run merge gates, move the branch safely.

The last step of a passed task, and also how waves, plans and workspaces land. Several may finish at once, so merges into one target queue and run their gates one at a time, and the target moves only when it still is where the gates saw it; merges into different targets run side by side. Callers get a result that says what to do next: conflicts, failing gates and stale notes are results of their own, not errors.

A merge commits and squashes the task's work, rebases onto the target or merges it in, waits for its turn, checks a task's notes and any change for conflict markers, runs the gates, renders the module map and changelog into a commit where asked, and then moves the target through `move-target.sh`. If the target or the merged branch moved meanwhile it starts over from bringing the target in, up to three attempts.

Consumes:
- The repository's factory config: merge gates, protected paths, after-merge hooks, whether to render the map and `CHANGELOG.md`
- The gate runner, and repo-map for stale notes and the rendered module map
- memory-store's changelog, for the text of `CHANGELOG.md` and the repository's changelog log
- The exit codes and output of `move-target.sh`

Provides:
- A merge outcome that never throws: merged, failed, conflict, gate failed, dirty, stale notes or conflict markers
- The one rule for bringing a target into a branch, also used before a wave's review, so a conflict solved in a merge commit does not come back there
- A guarded branch move under the merge lock, also used for syncing the central branches of plans and waves
- Saving a dead or stopped task's uncommitted work on its branch before its folder is reused, but for protected paths; with a git operation such as a rebase in progress it saves nothing and only the reason is logged
- Notice of the irreversible step right before it, so a resume can tell whether it happened
- One merge fact per landed task, with changed lines per file
- Changelog entries of a landing on the repository's default branch, in its log and, where configured, in `CHANGELOG.md`

Invariants:
- A merge moves the target by a fast-forward or a compare-and-swap, never to a commit that lacks its current tip; a fast-forward over which the checkout's uncommitted changes do not apply back is reset to the commit before
- Where merge gates apply, the landed tree is the gated one, but for rendered map pages and the changelog, which no gate judges; a workspace told to skip its gates lands ungated
- The target moves to a commit id, never to the merged branch by name: that branch may hold newer commits no gate ran on
- A commit that arrives on the merged branch during its merge is gated in a further attempt or stays on that branch; nothing resets it away
- A branch with merge commits of its own, or one whose commits must be kept, gets the target merged in, also when it started on a stack commit; any other is rebased, from a stack commit with only its own commits replayed. A rebase would drop the merges and bring their solved conflicts back
- A task's or workspace's merge commits are squashed away first, and its one commit is rebased
- A branch that already holds its target stays at its commit, unless it has a stack commit in its history: then it is still rebased, or gets one more merge commit when leftovers of its predecessors have to go
- No git step leaves a checkout half merged: uncommitted changes that do not apply back are restored on the earlier commit and the step fails
- A cancel ends waits but never cuts the branch move itself

State:
- One merge queue per target branch under `factory-merge-pool/targets/`, named by the URL-encoded branch
- Locks `factory-merge.lock` (a move) and `factory-after-merge.lock` (an after-merge hook); queues and locks lie under the git common dir, shared by all worktrees

Facts:
- A stacked task is squashed onto its stack commit even after its coder merged the target: squashed onto the target instead, the predecessors' changes would land as its own
- A stacked branch holds its predecessors' changes as they were when it started, not as they landed: its merge uses a computed base, the target as the branch holds it plus the stack, so what the target lacks of them goes
- Taking leftovers out of a branch that already holds the target never conflicts: where the branch changed the same lines or files, its version stays
- A merge holds its target's queue through gates, move and after-merge hooks: the next merge into that target waits for the hooks, a merge into another target does not
- The error text of a move the checkout's uncommitted changes refused is the end of the script's whole output with each NUL of its file list turned into a space, since clients store the text where NUL is refused; the script's own output keeps the NULs
- A merge that skips the queue can move the target under a queued one, which then brings it in again
- Gates are skipped when the round already passed the same gates on the same base and tree, or a wave's review or a plan's proof passed on this very commit
- Gates that ran while the merged branch moved count neither as passed nor as failed; when it moved in the last attempt too, the merge ends as failed, never as a failing gate
- After-merge hooks run only when the target is checked out in the primary checkout and a lockfile changed; a failing one is reported on a merge that stays landed
- A rebase that stopped with every conflict resolved by git's rerere is continued here instead of being called a conflict
- An open rebase found at the start fails the merge and is never aborted: it may hold the coder's resolution
- A failed map or changelog render does not stop the landing, and neither stops the other
- The merged branch gets its render only after that landed, and not at all when it moved meanwhile; a process that dies in between leaves the branch at the unrendered commit
- The render replaces the tip commit, but is a child commit when the branch's commits must stay reachable, as other repositories pin them
- The changelog log is written after the move: a process that dies in between leaves the entry out of the log
- Changelog entries of a landing on any branch but the default one are dropped here
- The commits made here pass git's options to skip commit hooks and signing, but the commit that removes a wave's acceptance tests skips only signing, and `git rebase` gets neither option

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

- [`packages/agent-factory/src/cli.ts`](../cli.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](../plan/plan-landing.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](../plan/plan-store.ts.md)
- [`packages/agent-factory/src/task/ops.ts`](ops.ts.md)
- [`packages/agent-factory/src/task/pipeline.ts`](pipeline.ts.md)
- [`packages/agent-factory/src/task/runner.ts`](runner.ts.md)
- [`packages/agent-factory/src/wave/review-preview.ts`](../wave/review-preview.ts.md)
- [`packages/agent-factory/src/wave/wave-process.ts`](../wave/wave-process.ts.md)
- [`packages/agent-factory/src/wave/wave-review.ts`](../wave/wave-review.ts.md)
- [`packages/agent-factory/src/workspace/workspace-land.ts`](../workspace/workspace-land.ts.md)
- [`packages/agent-factory/src/workspace/workspaces.ts`](../workspace/workspaces.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`saveDeadTaskWork`](#interface-saveDeadTaskWork) | function | ×5 | ×5 | Commits a dead task holder's work on its branch (contract task-branch) before the pool resets or removes its folder. A… | `packages/agent-factory/src/task/merge.ts:240-255` |
| [`mergeTask`](#interface-mergeTask) | function | ×4 | ×4 |  | `packages/agent-factory/src/task/merge.ts:799-806` |
| [`FailedGateRun`](#interface-FailedGateRun) | type | ×2 | ×2 | The gate run of a failed merge gate: its `failing` step is set. | `packages/agent-factory/src/task/merge.ts:182` |
| [`MergeResult`](#interface-MergeResult) | type | ×2 | ×2 | How a merge ended. `merged`: the main branch is at the task's commit (`merge.ok`). `failed`: nothing was merged, the… | `packages/agent-factory/src/task/merge.ts:195-202` |
| [`MergedTask`](#interface-MergedTask) | type | ×2 | ×2 | A task as `mergeTask` takes it, also a wave or a plan landing: its agents play no part in a merge. | `packages/agent-factory/src/task/merge.ts:82` |
| [`moveBranch`](#interface-moveBranch) | function | ×2 | ×2 | Moves `branch` to `commit` under the merge lock (`MOVE_TARGET_SCRIPT`); exit `TARGET_MOVED_EXIT` when the branch moved… | `packages/agent-factory/src/task/merge.ts:793-797` |
| [`CHECKOUT_RESET_EXIT`](#interface-CHECKOUT_RESET_EXIT) | constant | ×1 | ×1 | Exit code of `move-target.sh` when the checkout's uncommitted changes did not apply back: it was reset, nothing moved. | `packages/agent-factory/src/task/merge.ts:101` |
| [`MERGE_ATTEMPTS`](#interface-MERGE_ATTEMPTS) | constant | ×1 | ×1 | How often a merge brings the main branch in and runs its gates, again when that or the merged branch moved meanwhile. | `packages/agent-factory/src/task/merge.ts:103` |
| [`MergeOutcome`](#interface-MergeOutcome) | interface | ×1 | ×1 |  | `packages/agent-factory/src/task/merge.ts:204-207` |
| [`MergeRecord`](#interface-MergeRecord) | type | ×1 | ×2 | Whose merge it is: its gate runs' record, and the task's id for its merge fact (null: no merge fact, a wave or plan… | `packages/agent-factory/src/task/merge.ts:117` |
| [`SquashLanding`](#interface-SquashLanding) | interface | ×1 | ×1 |  | `packages/agent-factory/src/task/merge.ts:174-179` |
| [`TARGET_MOVED_EXIT`](#interface-TARGET_MOVED_EXIT) | constant | ×1 | ×1 | Exit code of `move-target.sh` when the branch moved past the base of the commit it was to move to: read again and retry. | `packages/agent-factory/src/task/merge.ts:99` |
| [`commitRestingWork`](#interface-commitRestingWork) | function | ×1 | ×1 | Commits a stopped task's work in `root` on its branch, but its protected paths. Null when committed or nothing to… | `packages/agent-factory/src/task/merge.ts:225-234` |
| [`integrateTarget`](#interface-integrateTarget) | function | ×1 | ×1 | Brings the target into the branch of `root`; the conflicting files, else null. | `packages/agent-factory/src/task/merge.ts:306-324` |
| [`mergeCommit`](#interface-mergeCommit) | function | ×1 | ×1 | The commit merging `theirs` into `ours` (first parent `ours`), built without a worktree; null with the conflicting… | `packages/agent-factory/src/task/merge.ts:290-295` |
| [`prepareTaskBranch`](#interface-prepareTaskBranch) | function | ×1 | ×1 | Commits the task's worktree (`commitWorktree`) and squashes its branch onto its base (`squashOntoBase`). | `packages/agent-factory/src/task/merge.ts:216-219` |
| [`rebaseWorktree`](#interface-rebaseWorktree) | function | ×1 | ×1 | Rebases the branch of `root` onto `mainBranch`. A conflicting rebase is aborted with `cleanup` and its conflicting… | `packages/agent-factory/src/task/merge.ts:262-284` |
| [`squashSubjects`](#interface-squashSubjects) | function | ×1 | ×1 | The subjects a squash lists: `onto..head` oldest first, without merges and stack commits (a conflict task's replaced… | `packages/agent-factory/src/task/merge.ts:411-414` |
| [`ChangelogEntry`](#interface-ChangelogEntry) | type | ×0 | ×0 | A changelog entry of a landing; `commit`: the one it names (a plan's wave), absent: the landing commit. | `packages/agent-factory/src/task/merge.ts:172` |
| [`MergeInput`](#interface-MergeInput) | interface | ×0 | ×0 |  | `packages/agent-factory/src/task/merge.ts:119-169` |
| [`squashCommit`](#interface-squashCommit) | function | ×0 | ×0 | The commit a squash lands for the gated `head` on `onto` (`MergeInput.squash`): `ref` set to `head`, then one commit of… | `packages/agent-factory/src/task/merge.ts:421-435` |

<a id="interface-saveDeadTaskWork"></a>

**`saveDeadTaskWork`** · `packages/agent-factory/src/task/merge.ts:240-255` · function · ×5 files · ×5 uses

```ts
export async function saveDeadTaskWork(slot: PiSlot, deadHolder: SlotOwner): Promise<void>
```

Commits a dead task holder's work on its branch (contract task-branch) before the pool resets or removes its folder.
A missing task, session or entry, or a checkout not ready, is logged and the changes stay uncommitted.

<a id="interface-mergeTask"></a>

**`mergeTask`** · `packages/agent-factory/src/task/merge.ts:799-806` · function · ×4 files · ×4 uses

```ts
export async function mergeTask(input: MergeInput): Promise<MergeOutcome>
```

<a id="interface-FailedGateRun"></a>

**`FailedGateRun`** · `packages/agent-factory/src/task/merge.ts:182` · type · ×2 files · ×2 uses

```ts
export type FailedGateRun
```

The gate run of a failed merge gate: its `failing` step is set.

<a id="interface-MergeResult"></a>

**`MergeResult`** · `packages/agent-factory/src/task/merge.ts:195-202` · type · ×2 files · ×2 uses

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

**`MergedTask`** · `packages/agent-factory/src/task/merge.ts:82` · type · ×2 files · ×2 uses

```ts
export type MergedTask
```

A task as `mergeTask` takes it, also a wave or a plan landing: its agents play no part in a merge.

<a id="interface-moveBranch"></a>

**`moveBranch`** · `packages/agent-factory/src/task/merge.ts:793-797` · function · ×2 files · ×2 uses

```ts
export async function moveBranch(move: BranchMove): Promise<CommandResult>
```

Moves `branch` to `commit` under the merge lock (`MOVE_TARGET_SCRIPT`); exit `TARGET_MOVED_EXIT` when the branch
moved meanwhile, `CHECKOUT_RESET_EXIT` when its checkout's uncommitted changes conflict with it, nothing moved. The
update is not killed by a cancel: a fast-forward cut in half leaves the branch's checkout partly updated.

<a id="interface-CHECKOUT_RESET_EXIT"></a>

**`CHECKOUT_RESET_EXIT`** · `packages/agent-factory/src/task/merge.ts:101` · constant · ×1 files · ×1 uses

```ts
export const CHECKOUT_RESET_EXIT
```

Exit code of `move-target.sh` when the checkout's uncommitted changes did not apply back: it was reset, nothing moved.

<a id="interface-MERGE_ATTEMPTS"></a>

**`MERGE_ATTEMPTS`** · `packages/agent-factory/src/task/merge.ts:103` · constant · ×1 files · ×1 uses

```ts
export const MERGE_ATTEMPTS
```

How often a merge brings the main branch in and runs its gates, again when that or the merged branch moved meanwhile.

<a id="interface-MergeOutcome"></a>

**`MergeOutcome`** · `packages/agent-factory/src/task/merge.ts:204-207` · interface · ×1 files · ×1 uses

```ts
export interface MergeOutcome
```

<a id="interface-MergeRecord"></a>

**`MergeRecord`** · `packages/agent-factory/src/task/merge.ts:117` · type · ×1 files · ×2 uses

```ts
export type MergeRecord
```

Whose merge it is: its gate runs' record, and the task's id for its merge fact (null: no merge fact, a wave or plan landing).

<a id="interface-SquashLanding"></a>

**`SquashLanding`** · `packages/agent-factory/src/task/merge.ts:174-179` · interface · ×1 files · ×1 uses

```ts
export interface SquashLanding
```

<a id="interface-TARGET_MOVED_EXIT"></a>

**`TARGET_MOVED_EXIT`** · `packages/agent-factory/src/task/merge.ts:99` · constant · ×1 files · ×1 uses

```ts
export const TARGET_MOVED_EXIT
```

Exit code of `move-target.sh` when the branch moved past the base of the commit it was to move to: read again and retry.

<a id="interface-commitRestingWork"></a>

**`commitRestingWork`** · `packages/agent-factory/src/task/merge.ts:225-234` · function · ×1 files · ×1 uses

```ts
export async function commitRestingWork(exec: Exec, root: string, task: MergedTask): Promise<string | null>
```

Commits a stopped task's work in `root` on its branch, but its protected paths. Null when committed or nothing to
commit; the reason, and no commit, when the checkout is not ready: such a folder is left for the next run.

<a id="interface-integrateTarget"></a>

**`integrateTarget`** · `packages/agent-factory/src/task/merge.ts:306-324` · function · ×1 files · ×1 uses

```ts
export async function integrateTarget(exec: Exec, cleanup: Exec, root: string, task: MergedTask, keepCommits = false): Promise<string[] | null>
```

Brings the target into the branch of `root`; the conflicting files, else null.
- A branch holding the target stays as it is
- One to keep (`keepCommits`) or with merge commits of its own gets the target merged in
- Any other is rebased; from a stack commit only its own commits replay
- A stacked branch with merge commits holds the predecessors' changes as they were when it started, not as they
  landed: its merge takes out what the target does not hold of them, also when the branch holds the target already
  (`withoutStackLeftovers`)

<a id="interface-mergeCommit"></a>

**`mergeCommit`** · `packages/agent-factory/src/task/merge.ts:290-295` · function · ×1 files · ×1 uses

```ts
export async function mergeCommit(exec: Exec, cwd: string, ours: string, theirs: string, message: string, mergeBase?: string): Promise<{ commit: string | null; conflicts: string[] }>
```

The commit merging `theirs` into `ours` (first parent `ours`), built without a worktree; null with the conflicting
paths. `mergeBase` (a commit or tree) replaces the merge base git finds.

<a id="interface-prepareTaskBranch"></a>

**`prepareTaskBranch`** · `packages/agent-factory/src/task/merge.ts:216-219` · function · ×1 files · ×1 uses

```ts
export async function prepareTaskBranch(exec: Exec, root: string, task: MergedTask, protectedGlobs: string[], message = task.title): Promise<void>
```

Commits the task's worktree (`commitWorktree`) and squashes its branch onto its base (`squashOntoBase`).

<a id="interface-rebaseWorktree"></a>

**`rebaseWorktree`** · `packages/agent-factory/src/task/merge.ts:262-284` · function · ×1 files · ×1 uses

```ts
export async function rebaseWorktree(exec: Exec, cleanup: Exec, root: string, mainBranch: string, stack: string | null = null): Promise<string[] | null>
```

Rebases the branch of `root` onto `mainBranch`. A conflicting rebase is aborted with `cleanup` and its conflicting
files returned, else null. Any other failure throws. `--autostash` carries what is not committed (protected paths)
over the rebase; when it does not apply back, the branch is reset to its commit before with them restored, and throws.

<a id="interface-squashSubjects"></a>

**`squashSubjects`** · `packages/agent-factory/src/task/merge.ts:411-414` · function · ×1 files · ×1 uses

```ts
export async function squashSubjects(exec: Exec, root: string, onto: string, head: string): Promise<string[]>
```

The subjects a squash lists: `onto..head` oldest first, without merges and stack commits (a conflict task's replaced head sits on one).

<a id="interface-ChangelogEntry"></a>

**`ChangelogEntry`** · `packages/agent-factory/src/task/merge.ts:172` · type · ×0 files · ×0 uses

```ts
export type ChangelogEntry
```

A changelog entry of a landing; `commit`: the one it names (a plan's wave), absent: the landing commit.

<a id="interface-MergeInput"></a>

**`MergeInput`** · `packages/agent-factory/src/task/merge.ts:119-169` · interface · ×0 files · ×0 uses

```ts
export interface MergeInput
```

<a id="interface-squashCommit"></a>

**`squashCommit`** · `packages/agent-factory/src/task/merge.ts:421-435` · function · ×0 files · ×0 uses

```ts
export async function squashCommit(exec: Exec, root: string, head: string, onto: string, squash: SquashLanding): Promise<string>
```

The commit a squash lands for the gated `head` on `onto` (`MergeInput.squash`): `ref` set to `head`, then
one commit of `head`'s tree on `onto`. `head` itself when it is one commit on `onto` or `onto` (then no ref is set).
Never on the target's tip of now: a target that moved during the gates fails the move (`TARGET_MOVED_EXIT`).
