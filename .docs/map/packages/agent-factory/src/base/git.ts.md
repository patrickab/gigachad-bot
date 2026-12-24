# `packages/agent-factory/src/base/git.ts`

The factory's git layer: reads branches, diffs and task state, snapshots work and removes worktrees.

Tasks, waves and plans all work in git worktrees and need the same answers: what a task changed, what it is based on, whether a rebase is stuck. Keeping these here fixes one answer to each.

Consumes:
- A command executor passed by the caller, which decides whether a cancel can stop the call
- `agent-subvol`, when on PATH, to delete package snapshots quickly

Provides:
- Snapshots of a working tree, untracked files included, as a tree or commit without touching its index, branch or files
- A task's base: the stack commit it started on while the branch builds on it, it is not on the target and no merge brought in newer target commits; else the merge base
- The merge base of a branch and its target, a tree for a branch with a stack commit in its history, against which the predecessors' changes are none of the branch's
- Diffs with lockfiles last and renames listed as two paths
- A patch id that ignores line numbers: a rebase keeps it unless the lines around the change differ

Invariants:
- Snapshots stage in a scratch index, never the checkout's own; a task's merge stages into the checkout's own index with the arguments built here
- The factory's code removes worktrees only through this file, so package snapshots are dropped first
- A repository's main working tree is never removed, and a task never runs in it
- Cleaning here leaves ignored files alone; the reset of a pi-slot folder runs a clean of its own that deletes them but for the paths it keeps

Facts:
- The scratch index must keep the original's mtime: with a fresh one git misses a same-size edit made within that time
- Untracked nested repositories are left out of staging: one without a commit makes `git add` fail, one with a commit would become a gitlink
- A git call whose stdout exceeds 4 million characters throws, except the tree merge, whose list of conflicts is cut silently there, while a patch is silently cut at 1 million
- Aborting a leftover rebase needs an executor that a cancel does not stop
- A failed `git worktree remove` is not final: the folder is deleted and the entry pruned afterwards

## Directory

- [`packages/agent-factory/src/base/`](../base.md)

## Imports

- [`packages/agent-factory/src/base/run.ts`](run.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](spawn.ts.md)
- [`packages/agent-factory/src/base/util.ts`](util.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/action.ts`](../actions/action.ts.md)
- [`packages/agent-factory/src/actions/actions-gates.ts`](../actions/actions-gates.ts.md)
- [`packages/agent-factory/src/actions/actions-settings.ts`](../actions/actions-settings.ts.md)
- [`packages/agent-factory/src/agents/role-child.ts`](../agents/role-child.ts.md)
- [`packages/agent-factory/src/agents/scout-runner.ts`](../agents/scout-runner.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](../agents/scouts.ts.md)
- [`packages/agent-factory/src/base/config.ts`](config.ts.md)
- [`packages/agent-factory/src/base/dependency-checkouts.ts`](dependency-checkouts.ts.md)
- [`packages/agent-factory/src/pi/agent-tools.ts`](../pi/agent-tools.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](../pi/task-session.ts.md)
- [`packages/agent-factory/src/pi/thread-supervisors.ts`](../pi/thread-supervisors.ts.md)
- [`packages/agent-factory/src/plan/architect.ts`](../plan/architect.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](../plan/plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](../plan/plan-landing.ts.md)
- [`packages/agent-factory/src/plan/plan-startable.ts`](../plan/plan-startable.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](../plan/plan-store.ts.md)
- [`packages/agent-factory/src/plan/sync-facts.ts`](../plan/sync-facts.ts.md)
- [`packages/agent-factory/src/plan/target-sync.ts`](../plan/target-sync.ts.md)
- [`packages/agent-factory/src/pool/app-claims.ts`](../pool/app-claims.ts.md)
- [`packages/agent-factory/src/pool/borrowed-folder.ts`](../pool/borrowed-folder.ts.md)
- [`packages/agent-factory/src/pool/pi-slots-folder.ts`](../pool/pi-slots-folder.ts.md)
- [`packages/agent-factory/src/pool/pi-slots.ts`](../pool/pi-slots.ts.md)
- [`packages/agent-factory/src/release.ts`](../release.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/task/commit-writer.ts`](../task/commit-writer.ts.md)
- [`packages/agent-factory/src/task/gates.ts`](../task/gates.ts.md)
- [`packages/agent-factory/src/task/land-hook.ts`](../task/land-hook.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/merge.ts`](../task/merge.ts.md)
- [`packages/agent-factory/src/task/ops.ts`](../task/ops.ts.md)
- [`packages/agent-factory/src/task/pipeline.ts`](../task/pipeline.ts.md)
- [`packages/agent-factory/src/task/reviewer.ts`](../task/reviewer.ts.md)
- [`packages/agent-factory/src/task/target-moved.ts`](../task/target-moved.ts.md)
- [`packages/agent-factory/src/task/task-steps.ts`](../task/task-steps.ts.md)
- [`packages/agent-factory/src/task/worktree-sync.ts`](../task/worktree-sync.ts.md)
- [`packages/agent-factory/src/views/brainstorm-answer.ts`](../views/brainstorm-answer.ts.md)
- [`packages/agent-factory/src/views/plan-card.ts`](../views/plan-card.ts.md)
- [`packages/agent-factory/src/wave/gates-prove.ts`](../wave/gates-prove.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)
- [`packages/agent-factory/src/wave/release-promotion.ts`](../wave/release-promotion.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](../wave/review-each.ts.md)
- [`packages/agent-factory/src/wave/role-figures.ts`](../wave/role-figures.ts.md)
- [`packages/agent-factory/src/wave/wave-cancel.ts`](../wave/wave-cancel.ts.md)
- [`packages/agent-factory/src/wave/wave-declare.ts`](../wave/wave-declare.ts.md)
- [`packages/agent-factory/src/wave/wave-fixes.ts`](../wave/wave-fixes.ts.md)
- [`packages/agent-factory/src/wave/wave-process.ts`](../wave/wave-process.ts.md)
- [`packages/agent-factory/src/wave/wave-queue.ts`](../wave/wave-queue.ts.md)
- [`packages/agent-factory/src/wave/wave-retry.ts`](../wave/wave-retry.ts.md)
- [`packages/agent-factory/src/wave/wave-review.ts`](../wave/wave-review.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](../wave/wave-task-steps.ts.md)
- [`packages/agent-factory/src/workspace/sync-dependents.ts`](../workspace/sync-dependents.ts.md)
- [`packages/agent-factory/src/workspace/workspace-land.ts`](../workspace/workspace-land.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review-runner.ts`](../workspace/workspace-review-runner.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review.ts`](../workspace/workspace-review.ts.md)
- [`packages/agent-factory/src/workspace/workspace-sync.ts`](../workspace/workspace-sync.ts.md)
- [`packages/agent-factory/src/workspace/workspaces.ts`](../workspace/workspaces.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`git`](#interface-git) | function | ×42 | ×200 | Stdout of `git &lt;args>` in `cwd`, trimmed. Throws with the end of the output when git fails. | `packages/agent-factory/src/base/git.ts:26-33` |
| [`primaryCheckout`](#interface-primaryCheckout) | function | ×12 | ×19 | Primary checkout of the repository `cwd` belongs to, and its git directory (where the merge lock lives). | `packages/agent-factory/src/base/git.ts:98-101` |
| [`isAncestor`](#interface-isAncestor) | function | ×9 | ×14 | Whether `ancestor` is an ancestor of (or is) `commit`. Throws when git fails otherwise. | `packages/agent-factory/src/base/git.ts:161-165` |
| [`nulList`](#interface-nulList) | function | ×8 | ×14 |  | `packages/agent-factory/src/base/git.ts:52-54` |
| [`mergeTrees`](#interface-mergeTrees) | function | ×7 | ×11 | `git merge-tree --write-tree` of `theirs` onto `ours` from `base` (commits or trees): the tree and the conflicting… | `packages/agent-factory/src/base/git.ts:87-93` |
| [`snapshotCommit`](#interface-snapshotCommit) | function | ×7 | ×7 | The working tree of `root` (`snapshotTree`) as a commit on HEAD; no branch, index or file is touched. | `packages/agent-factory/src/base/git.ts:136-140` |
| [`snapshotTree`](#interface-snapshotTree) | function | ×6 | ×9 | Tree id of the working tree of `root` as it is now: tracked and untracked files, ignored ones left out. Staged in a… | `packages/agent-factory/src/base/git.ts:116-133` |
| [`treeDiff`](#interface-treeDiff) | function | ×6 | ×6 | The tree `tree` (`snapshotTree`: untracked files included) against `base`. `LOCKFILES` go last in the patch. | `packages/agent-factory/src/base/git.ts:273-285` |
| [`TaskDiff`](#interface-TaskDiff) | interface | ×5 | ×10 |  | `packages/agent-factory/src/base/git.ts:263-270` |
| [`checkedOutBranch`](#interface-checkedOutBranch) | function | ×5 | ×5 | The short name of the branch checked out in `cwd`: a linked worktree answers its own. | `packages/agent-factory/src/base/git.ts:45-50` |
| [`removeWorktree`](#interface-removeWorktree) | function | ×5 | ×7 | Removes the worktree `path` of `repo` whatever it holds: its package snapshots, its folder (also one git left behind)… | `packages/agent-factory/src/base/git.ts:389-397` |
| [`taskBase`](#interface-taskBase) | function | ×5 | ×10 | The commit the task's own change sits on: its stack commit, else the merge base of HEAD and its target branch. What is… | `packages/agent-factory/src/base/git.ts:211-213` |
| [`abortLeftoverRebase`](#interface-abortLeftoverRebase) | function | ×3 | ×4 | Aborts a rebase that a killed merge left behind in `root`. `exec` must be one a cancel does not stop. | `packages/agent-factory/src/base/git.ts:258-261` |
| [`conflictMarkerFiles`](#interface-conflictMarkerFiles) | function | ×3 | ×3 | The files of `base..head` whose added lines hold a merge's conflict markers, sorted: `git diff --check` reports a… | `packages/agent-factory/src/base/git.ts:304-315` |
| [`targetMergeBase`](#interface-targetMergeBase) | function | ×3 | ×4 | What `head` and its target are merged from, a commit or a tree: their merge base, with the changes of a stack commit in… | `packages/agent-factory/src/base/git.ts:199-205` |
| [`worktreePath`](#interface-worktreePath) | function | ×3 | ×3 | Where a worktree named `name` of `repo` lies when `agent-worktree` does not choose. | `packages/agent-factory/src/base/git.ts:405-407` |
| [`LOCKFILES`](#interface-LOCKFILES) | constant | ×2 | ×2 | Lockfiles: their bodies are noise in a review and go last in a patch. A change to one makes a merge run… | `packages/agent-factory/src/base/git.ts:23` |
| [`assertCheckoutReady`](#interface-assertCheckoutReady) | function | ×2 | ×4 | Throws unless `root` is on `branch` with no merge, cherry-pick, revert or rebase in progress. | `packages/agent-factory/src/base/git.ts:229-235` |
| [`factoryPackageDir`](#interface-factoryPackageDir) | function | ×2 | ×4 | The folder of the factory's package in `commit` of `repo`: the nearest package.json up to two folders deep named… | `packages/agent-factory/src/base/git.ts:63-78` |
| [`packagePathspec`](#interface-packagePathspec) | constant | ×2 | ×3 | The pathspec that narrows a log to the factory's package: none when it is the repository's root. | `packages/agent-factory/src/base/git.ts:81` |
| [`rebaseInProgress`](#interface-rebaseInProgress) | function | ×2 | ×4 | The conflicting (unmerged) files of a rebase in progress in `root`, or null when no rebase is in progress. | `packages/agent-factory/src/base/git.ts:238-242` |
| [`stackBase`](#interface-stackBase) | function | ×2 | ×2 | The stack commit the task's own change sits on (`stackInHistory`): it holds predecessors' changes that are not the… | `packages/agent-factory/src/base/git.ts:187-192` |
| [`stackInHistory`](#interface-stackInHistory) | function | ×2 | ×3 | The stack commit the task started on (`baseSha`) while it is in HEAD's history and not on the target, also after the… | `packages/agent-factory/src/base/git.ts:173-181` |
| [`worktreeChangedPaths`](#interface-worktreeChangedPaths) | function | ×2 | ×2 | The paths that differ between `base` and the working tree of `root` (`snapshotTree`: untracked files included). | `packages/agent-factory/src/base/git.ts:293-295` |
| [`worktreeChanges`](#interface-worktreeChanges) | function | ×2 | ×6 | True when tracked files in `root` differ from HEAD, staged or not; with `untracked`, also untracked files that are not… | `packages/agent-factory/src/base/git.ts:248-250` |
| [`addAllArgs`](#interface-addAllArgs) | function | ×1 | ×1 | `git add -A` arguments that leave out untracked nested repositories: one without a commit makes `add` fail, one with a… | `packages/agent-factory/src/base/git.ts:107-110` |
| [`changeId`](#interface-changeId) | function | ×1 | ×1 | The patch id of `tree` against `base` (`git patch-id --stable`): the same for the same change whatever `base` is, so a… | `packages/agent-factory/src/base/git.ts:321-326` |
| [`commitTitlesIfPresent`](#interface-commitTitlesIfPresent) | function | ×1 | ×1 | The short hash and subject line of each of `commits` (full hashes) still in the repository, by full hash: at most one… | `packages/agent-factory/src/base/git.ts:366-374` |
| [`diffFileCounts`](#interface-diffFileCounts) | function | ×1 | ×2 | Added and removed lines per changed path of `tree` against `base`, no renames. | `packages/agent-factory/src/base/git.ts:336-342` |
| [`diffFileCountsIfPresent`](#interface-diffFileCountsIfPresent) | function | ×1 | ×2 | `diffFileCounts`, or null when the repository, `base` or `tree` is gone. | `packages/agent-factory/src/base/git.ts:360-363` |
| [`localBranches`](#interface-localBranches) | function | ×1 | ×1 | The names of the repository's local branches. | `packages/agent-factory/src/base/git.ts:36-39` |
| [`removeUntracked`](#interface-removeUntracked) | function | ×1 | ×1 | Deletes the untracked files of `root` that are not ignored. Never `-x`: ignored files (caches, deps) stay. | `packages/agent-factory/src/base/git.ts:253-255` |
| [`targetMoved`](#interface-targetMoved) | function | ×1 | ×3 | Whether the target branch holds commits the task branch does not build on yet. | `packages/agent-factory/src/base/git.ts:216-218` |
| [`taskGit`](#interface-taskGit) | function | ×1 | ×1 | The task's git identity. Throws when `cwd` is not the root of a linked git worktree on a branch with at least one… | `packages/agent-factory/src/base/git.ts:147-158` |
| [`FileCounts`](#interface-FileCounts) | interface | ×0 | ×0 |  | `packages/agent-factory/src/base/git.ts:328-333` |
| [`TaskGit`](#interface-TaskGit) | type | ×0 | ×0 |  | `packages/agent-factory/src/base/git.ts:95` |
| [`dropPackageSnapshots`](#interface-dropPackageSnapshots) | function | ×0 | ×0 | Deletes the package snapshots of the worktree `path` (btrfs subvolumes, `agent-subvol` when on PATH), for a caller that… | `packages/agent-factory/src/base/git.ts:380-382` |

<a id="interface-git"></a>

**`git`** · `packages/agent-factory/src/base/git.ts:26-33` · function · ×42 files · ×200 uses

```ts
export async function git(exec: Exec, cwd: string, args: string[], env?: Record<string, string>): Promise<string>
```

Stdout of `git <args>` in `cwd`, trimmed. Throws with the end of the output when git fails.

<a id="interface-primaryCheckout"></a>

**`primaryCheckout`** · `packages/agent-factory/src/base/git.ts:98-101` · function · ×12 files · ×19 uses

```ts
export async function primaryCheckout(exec: Exec, cwd: string): Promise<{ primary: string; gitDir: string }>
```

Primary checkout of the repository `cwd` belongs to, and its git directory (where the merge lock lives).

<a id="interface-isAncestor"></a>

**`isAncestor`** · `packages/agent-factory/src/base/git.ts:161-165` · function · ×9 files · ×14 uses

```ts
export async function isAncestor(exec: Exec, root: string, ancestor: string, commit: string): Promise<boolean>
```

Whether `ancestor` is an ancestor of (or is) `commit`. Throws when git fails otherwise.

<a id="interface-nulList"></a>

**`nulList`** · `packages/agent-factory/src/base/git.ts:52-54` · function · ×8 files · ×14 uses

```ts
export function nulList(text: string): string[]
```

<a id="interface-mergeTrees"></a>

**`mergeTrees`** · `packages/agent-factory/src/base/git.ts:87-93` · function · ×7 files · ×11 uses

```ts
export async function mergeTrees(exec: Exec, cwd: string, base: string, ours: string, theirs: string, { prefersOurs = false } = {}): Promise<{ tree: string; conflicts: string[] }>
```

`git merge-tree --write-tree` of `theirs` onto `ours` from `base` (commits or trees): the tree and the conflicting
paths. `prefersOurs` takes `ours` where lines conflict.

<a id="interface-snapshotCommit"></a>

**`snapshotCommit`** · `packages/agent-factory/src/base/git.ts:136-140` · function · ×7 files · ×7 uses

```ts
export async function snapshotCommit(exec: Exec, root: string, message: string): Promise<string>
```

The working tree of `root` (`snapshotTree`) as a commit on HEAD; no branch, index or file is touched.

<a id="interface-snapshotTree"></a>

**`snapshotTree`** · `packages/agent-factory/src/base/git.ts:116-133` · function · ×6 files · ×9 uses

```ts
export async function snapshotTree(exec: Exec, root: string): Promise<string>
```

Tree id of the working tree of `root` as it is now: tracked and untracked files, ignored ones left out. Staged in a
scratch copy of its index: the checkout's own index stays as it is.

<a id="interface-treeDiff"></a>

**`treeDiff`** · `packages/agent-factory/src/base/git.ts:273-285` · function · ×6 files · ×6 uses

```ts
export async function treeDiff(exec: Exec, root: string, base: string, tree: string): Promise<TaskDiff>
```

The tree `tree` (`snapshotTree`: untracked files included) against `base`. `LOCKFILES` go last in the patch.

<a id="interface-TaskDiff"></a>

**`TaskDiff`** · `packages/agent-factory/src/base/git.ts:263-270` · interface · ×5 files · ×10 uses

```ts
export interface TaskDiff
```

<a id="interface-checkedOutBranch"></a>

**`checkedOutBranch`** · `packages/agent-factory/src/base/git.ts:45-50` · function · ×5 files · ×5 uses

```ts
export async function checkedOutBranch(exec: Exec, cwd: string | undefined): Promise<string>
```

The short name of the branch checked out in `cwd`: a linked worktree answers its own.

<a id="interface-removeWorktree"></a>

**`removeWorktree`** · `packages/agent-factory/src/base/git.ts:389-397` · function · ×5 files · ×7 uses

```ts
export async function removeWorktree(exec: Exec, repo: string, path: string): Promise<void>
```

Removes the worktree `path` of `repo` whatever it holds: its package snapshots, its folder (also one git left behind)
and git's note of it. A path that does not exist is no error; throws when the folder or the note stays.
- Refuses a repository's main working tree (its `.git` is a directory): the folder would go with its repository

<a id="interface-taskBase"></a>

**`taskBase`** · `packages/agent-factory/src/base/git.ts:211-213` · function · ×5 files · ×10 uses

```ts
export async function taskBase(exec: Exec, root: string, task: TaskBaseInput, head = "HEAD"): Promise<string>
```

The commit the task's own change sits on: its stack commit, else the merge base of HEAD and its target branch. What
is in it is not the task's. The diff is taken against it, and `factory.yaml` and the role prompts are read from it.

<a id="interface-abortLeftoverRebase"></a>

**`abortLeftoverRebase`** · `packages/agent-factory/src/base/git.ts:258-261` · function · ×3 files · ×4 uses

```ts
export async function abortLeftoverRebase(exec: Exec, root: string): Promise<void>
```

Aborts a rebase that a killed merge left behind in `root`. `exec` must be one a cancel does not stop.

<a id="interface-conflictMarkerFiles"></a>

**`conflictMarkerFiles`** · `packages/agent-factory/src/base/git.ts:304-315` · function · ×3 files · ×3 uses

```ts
export async function conflictMarkerFiles(exec: Exec, root: string, base: string, head: string): Promise<string[]>
```

The files of `base..head` whose added lines hold a merge's conflict markers, sorted: `git diff --check` reports a
marker line and the file at `head` opens a conflict (`<<<<<<<`). A lone `=======` (a setext heading) is no conflict.

<a id="interface-targetMergeBase"></a>

**`targetMergeBase`** · `packages/agent-factory/src/base/git.ts:199-205` · function · ×3 files · ×4 uses

```ts
export async function targetMergeBase(exec: Exec, root: string, task: TaskBaseInput, head = "HEAD"): Promise<string>
```

What `head` and its target are merged from, a commit or a tree: their merge base, with the changes of a stack commit
in `head`'s history on top, the target's lines where both conflict. Against it the stack's changes are no change of
the branch, so only what the target itself holds of them stays.

<a id="interface-worktreePath"></a>

**`worktreePath`** · `packages/agent-factory/src/base/git.ts:405-407` · function · ×3 files · ×3 uses

```ts
export function worktreePath(repo: string, name: string): string
```

Where a worktree named `name` of `repo` lies when `agent-worktree` does not choose.

<a id="interface-LOCKFILES"></a>

**`LOCKFILES`** · `packages/agent-factory/src/base/git.ts:23` · constant · ×2 files · ×2 uses

```ts
export const LOCKFILES
```

Lockfiles: their bodies are noise in a review and go last in a patch. A change to one makes a merge run `hooks.after_merge`.

<a id="interface-assertCheckoutReady"></a>

**`assertCheckoutReady`** · `packages/agent-factory/src/base/git.ts:229-235` · function · ×2 files · ×4 uses

```ts
export async function assertCheckoutReady(exec: Exec, root: string, branch: string): Promise<void>
```

Throws unless `root` is on `branch` with no merge, cherry-pick, revert or rebase in progress.

<a id="interface-factoryPackageDir"></a>

**`factoryPackageDir`** · `packages/agent-factory/src/base/git.ts:63-78` · function · ×2 files · ×4 uses

```ts
export async function factoryPackageDir(exec: Exec, repo: string, commit: string): Promise<string>
```

The folder of the factory's package in `commit` of `repo`: the nearest package.json up to two folders deep named
`agent-factory` (a monorepo, e.g. `packages/agent-factory`), else `""`: the repository's root is the factory.

<a id="interface-packagePathspec"></a>

**`packagePathspec`** · `packages/agent-factory/src/base/git.ts:81` · constant · ×2 files · ×3 uses

```ts
export const packagePathspec
```

The pathspec that narrows a log to the factory's package: none when it is the repository's root.

<a id="interface-rebaseInProgress"></a>

**`rebaseInProgress`** · `packages/agent-factory/src/base/git.ts:238-242` · function · ×2 files · ×4 uses

```ts
export async function rebaseInProgress(exec: Exec, root: string): Promise<string[] | null>
```

The conflicting (unmerged) files of a rebase in progress in `root`, or null when no rebase is in progress.

<a id="interface-stackBase"></a>

**`stackBase`** · `packages/agent-factory/src/base/git.ts:187-192` · function · ×2 files · ×2 uses

```ts
export async function stackBase(exec: Exec, root: string, task: TaskBaseInput, head = "HEAD"): Promise<string | null>
```

The stack commit the task's own change sits on (`stackInHistory`): it holds predecessors' changes that are not the
task's. Null once a merge brought in target commits it does not hold: the change then sits on those.

<a id="interface-stackInHistory"></a>

**`stackInHistory`** · `packages/agent-factory/src/base/git.ts:173-181` · function · ×2 files · ×3 uses

```ts
export async function stackInHistory(exec: Exec, root: string, task: TaskBaseInput, head = "HEAD"): Promise<string | null>
```

The stack commit the task started on (`baseSha`) while it is in HEAD's history and not on the target, also after the
target was merged into the branch. Null otherwise, also once rebased off it or pruned.

<a id="interface-worktreeChangedPaths"></a>

**`worktreeChangedPaths`** · `packages/agent-factory/src/base/git.ts:293-295` · function · ×2 files · ×2 uses

```ts
export async function worktreeChangedPaths(exec: Exec, root: string, base: string): Promise<string[]>
```

The paths that differ between `base` and the working tree of `root` (`snapshotTree`: untracked files included).

<a id="interface-worktreeChanges"></a>

**`worktreeChanges`** · `packages/agent-factory/src/base/git.ts:248-250` · function · ×2 files · ×6 uses

```ts
export async function worktreeChanges(exec: Exec, root: string, untracked: boolean): Promise<boolean>
```

True when tracked files in `root` differ from HEAD, staged or not; with `untracked`, also untracked files that are not
ignored (explicit: porcelain follows `status.showUntrackedFiles` and `git clean` does not).

<a id="interface-addAllArgs"></a>

**`addAllArgs`** · `packages/agent-factory/src/base/git.ts:107-110` · function · ×1 files · ×1 uses

```ts
export async function addAllArgs(exec: Exec, root: string, env?: Record<string, string>): Promise<string[]>
```

`git add -A` arguments that leave out untracked nested repositories: one without a commit makes `add` fail, one
with a commit would be staged as a gitlink. Git lists both with a trailing slash.

<a id="interface-changeId"></a>

**`changeId`** · `packages/agent-factory/src/base/git.ts:321-326` · function · ×1 files · ×1 uses

```ts
export async function changeId(exec: Exec, root: string, base: string, tree: string): Promise<string>
```

The patch id of `tree` against `base` (`git patch-id --stable`): the same for the same change whatever `base` is,
so a rebase without conflict keeps it.

<a id="interface-commitTitlesIfPresent"></a>

**`commitTitlesIfPresent`** · `packages/agent-factory/src/base/git.ts:366-374` · function · ×1 files · ×1 uses

```ts
export async function commitTitlesIfPresent(exec: Exec, root: string, commits: readonly string[]): Promise<Map<string, { hash: string; title: string }>>
```

The short hash and subject line of each of `commits` (full hashes) still in the repository, by full hash: at most one git spawn.

<a id="interface-diffFileCounts"></a>

**`diffFileCounts`** · `packages/agent-factory/src/base/git.ts:336-342` · function · ×1 files · ×2 uses

```ts
export async function diffFileCounts(exec: Exec, root: string, base: string, tree: string): Promise<FileCounts[]>
```

Added and removed lines per changed path of `tree` against `base`, no renames.

<a id="interface-diffFileCountsIfPresent"></a>

**`diffFileCountsIfPresent`** · `packages/agent-factory/src/base/git.ts:360-363` · function · ×1 files · ×2 uses

```ts
export async function diffFileCountsIfPresent(exec: Exec, root: string, base: string, tree: string): Promise<FileCounts[] | null>
```

`diffFileCounts`, or null when the repository, `base` or `tree` is gone.

<a id="interface-localBranches"></a>

**`localBranches`** · `packages/agent-factory/src/base/git.ts:36-39` · function · ×1 files · ×1 uses

```ts
export async function localBranches(exec: Exec, cwd: string): Promise<string[]>
```

The names of the repository's local branches.

<a id="interface-removeUntracked"></a>

**`removeUntracked`** · `packages/agent-factory/src/base/git.ts:253-255` · function · ×1 files · ×1 uses

```ts
export async function removeUntracked(exec: Exec, root: string): Promise<void>
```

Deletes the untracked files of `root` that are not ignored. Never `-x`: ignored files (caches, deps) stay.

<a id="interface-targetMoved"></a>

**`targetMoved`** · `packages/agent-factory/src/base/git.ts:216-218` · function · ×1 files · ×3 uses

```ts
export async function targetMoved(exec: Exec, root: string, task: Pick<TaskGit, "mainBranch">): Promise<boolean>
```

Whether the target branch holds commits the task branch does not build on yet.

<a id="interface-taskGit"></a>

**`taskGit`** · `packages/agent-factory/src/base/git.ts:147-158` · function · ×1 files · ×1 uses

```ts
export async function taskGit(exec: Exec, cwd: string, target: string): Promise<TaskGit>
```

The task's git identity. Throws when `cwd` is not the root of a linked git worktree on a branch with at least one
commit, or the branch it merges into (`target`, `settings.branch`) does not exist. A task never runs in the
repository's main checkout: that tree is the user's.

<a id="interface-FileCounts"></a>

**`FileCounts`** · `packages/agent-factory/src/base/git.ts:328-333` · interface · ×0 files · ×0 uses

```ts
export interface FileCounts
```

<a id="interface-TaskGit"></a>

**`TaskGit`** · `packages/agent-factory/src/base/git.ts:95` · type · ×0 files · ×0 uses

```ts
export type TaskGit
```

<a id="interface-dropPackageSnapshots"></a>

**`dropPackageSnapshots`** · `packages/agent-factory/src/base/git.ts:380-382` · function · ×0 files · ×0 uses

```ts
export async function dropPackageSnapshots(exec: Exec, path: string): Promise<void>
```

Deletes the package snapshots of the worktree `path` (btrfs subvolumes, `agent-subvol` when on PATH), for a caller
that removes the worktree next: one call each, where `git worktree remove` deletes every file of them.
