# `packages/agent-factory/src/base/git.ts`

The factory's git layer: reads branches, diffs and task state, snapshots and merges work and removes worktrees.

Tasks, waves and plans all work in git worktrees and need the same answers: what a task changed, what it is based on, whether a rebase is stuck. Keeping these here fixes one answer to each.

Consumes:
- A command executor passed by the caller, which decides whether a cancel can stop the call
- `agent-subvol`, when on PATH, to delete package snapshots quickly
- The package.json files of a commit: the root's workspaces and each member's name and dependencies

Provides:
- Snapshots of a working tree as a tree or commit without touching its index, branch or files: untracked files included by default, on request exactly the files of the index with their working tree edits, one deleted only on disk kept as staged unless it is unmerged
- A task's base: the stack commit (a predecessor's work it started on) while the branch builds on it, it is not on the target and no merge brought in newer target commits; else the merge base, for a conflict task with its conflicting commit merged in and the markers left
- The merge base of a branch and its target, a tree for a branch with a stack commit in its history, against which the predecessors' changes are none of the branch's
- Diffs with lockfiles last and renames listed as two paths, line counts per file and a patch id of a change
- A patch split into its per-file sections, each with the path it names
- Trees and commits put together without a worktree: merges with or without conflicts, files taken from another commit, a caller's own change in a scratch index
- The files whose added lines hold conflict markers
- The folders a factory release runs on: its package and its `workspace:` dependencies, direct and transitive

Invariants:
- Snapshots stage in a scratch index, never the checkout's own
- No other code runs `git worktree remove` than the removal here, which drops package snapshots first
- A repository's main working tree is never removed, and a task never runs in it
- Removing untracked files leaves ignored ones alone

Facts:
- Despite the header, besides removing untracked files, aborting a leftover rebase and removing a worktree also write a checkout
- The scratch index of a snapshot must keep the original's mtime: with a fresh one git misses a same-size edit made within that time
- `git add -u` stages deletions, so the index-only snapshot excludes the files deleted on disk by literal pathspec
- An unmerged path is not excluded there: it has nothing staged, and `write-tree` fails while it stays unmerged
- Untracked nested repositories are left out of staging: one without a commit makes `git add` fail, one with a commit would become a gitlink
- The plain `git` call throws on more than 4 million characters of output; the tree merge's conflict list is cut silently there and a patch part silently at 1 million
- Aborting a leftover rebase needs an executor that a cancel does not stop
- A failed `git worktree remove` is not final: the folder is deleted and the entry pruned afterwards
- The release folders follow only `dependencies` with a `workspace:` version, not dev or optional ones, and it throws for one that is no workspace member
- Workspace patterns are understood only as a folder or `<folder>/*`
- Preferring one side's lines does not settle a file that side or the other deleted: the merge preferring ours takes ours' whole file then
- A conflict task's base is made as a new commit on each call once its branch left the commit it started on: compare its tree, not its id
- Diff counts and commit titles answer null or empty when the repository or an object is gone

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
- [`packages/agent-factory/src/actions/agent-tools.ts`](../actions/agent-tools.ts.md)
- [`packages/agent-factory/src/actions/brainstorm-session.ts`](../actions/brainstorm-session.ts.md)
- [`packages/agent-factory/src/actions/map-tools.ts`](../actions/map-tools.ts.md)
- [`packages/agent-factory/src/actions/thread-supervisors.ts`](../actions/thread-supervisors.ts.md)
- [`packages/agent-factory/src/agents/changed-exports.ts`](../agents/changed-exports.ts.md)
- [`packages/agent-factory/src/agents/reads.ts`](../agents/reads.ts.md)
- [`packages/agent-factory/src/agents/role-child.ts`](../agents/role-child.ts.md)
- [`packages/agent-factory/src/agents/scout-runner.ts`](../agents/scout-runner.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](../agents/scouts.ts.md)
- [`packages/agent-factory/src/base/config.ts`](config.ts.md)
- [`packages/agent-factory/src/base/dependency-checkouts.ts`](dependency-checkouts.ts.md)
- [`packages/agent-factory/src/base/release-roots.ts`](release-roots.ts.md)
- [`packages/agent-factory/src/central-worktree/fork.ts`](../central-worktree/fork.ts.md)
- [`packages/agent-factory/src/central-worktree/proof.ts`](../central-worktree/proof.ts.md)
- [`packages/agent-factory/src/central-worktree/sync.ts`](../central-worktree/sync.ts.md)
- [`packages/agent-factory/src/plan/architect.ts`](../plan/architect.ts.md)
- [`packages/agent-factory/src/plan/link-changes.ts`](../plan/link-changes.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](../plan/plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](../plan/plan-landing.ts.md)
- [`packages/agent-factory/src/plan/plan-startable.ts`](../plan/plan-startable.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](../plan/plan-store.ts.md)
- [`packages/agent-factory/src/plan/report-finding.ts`](../plan/report-finding.ts.md)
- [`packages/agent-factory/src/plan/sync-facts.ts`](../plan/sync-facts.ts.md)
- [`packages/agent-factory/src/pool/app-claims.ts`](../pool/app-claims.ts.md)
- [`packages/agent-factory/src/pool/borrowed-folder.ts`](../pool/borrowed-folder.ts.md)
- [`packages/agent-factory/src/pool/pi-slots-folder.ts`](../pool/pi-slots-folder.ts.md)
- [`packages/agent-factory/src/pool/pi-slots.ts`](../pool/pi-slots.ts.md)
- [`packages/agent-factory/src/release.ts`](../release.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/task/after-merge.ts`](../task/after-merge.ts.md)
- [`packages/agent-factory/src/task/diff-pages.ts`](../task/diff-pages.ts.md)
- [`packages/agent-factory/src/task/gates.ts`](../task/gates.ts.md)
- [`packages/agent-factory/src/task/land-hook.ts`](../task/land-hook.ts.md)
- [`packages/agent-factory/src/task/landing-commit.ts`](../task/landing-commit.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/merge.ts`](../task/merge.ts.md)
- [`packages/agent-factory/src/task/ops.ts`](../task/ops.ts.md)
- [`packages/agent-factory/src/task/pipeline.ts`](../task/pipeline.ts.md)
- [`packages/agent-factory/src/task/prepare-branch.ts`](../task/prepare-branch.ts.md)
- [`packages/agent-factory/src/task/reviewer.ts`](../task/reviewer.ts.md)
- [`packages/agent-factory/src/task/runner.ts`](../task/runner.ts.md)
- [`packages/agent-factory/src/task/task-steps.ts`](../task/task-steps.ts.md)
- [`packages/agent-factory/src/task/upstream.ts`](../task/upstream.ts.md)
- [`packages/agent-factory/src/task/worktree-sync.ts`](../task/worktree-sync.ts.md)
- [`packages/agent-factory/src/views/brainstorm-answer.ts`](../views/brainstorm-answer.ts.md)
- [`packages/agent-factory/src/views/plan-card.ts`](../views/plan-card.ts.md)
- [`packages/agent-factory/src/views/session-landings.ts`](../views/session-landings.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)
- [`packages/agent-factory/src/wave/release-promotion.ts`](../wave/release-promotion.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](../wave/review-each.ts.md)
- [`packages/agent-factory/src/wave/role-figures.ts`](../wave/role-figures.ts.md)
- [`packages/agent-factory/src/wave/wave-declare.ts`](../wave/wave-declare.ts.md)
- [`packages/agent-factory/src/wave/wave-fixes.ts`](../wave/wave-fixes.ts.md)
- [`packages/agent-factory/src/wave/wave-links.ts`](../wave/wave-links.ts.md)
- [`packages/agent-factory/src/wave/wave-map-update.ts`](../wave/wave-map-update.ts.md)
- [`packages/agent-factory/src/wave/wave-process.ts`](../wave/wave-process.ts.md)
- [`packages/agent-factory/src/wave/wave-queue.ts`](../wave/wave-queue.ts.md)
- [`packages/agent-factory/src/wave/wave-retry.ts`](../wave/wave-retry.ts.md)
- [`packages/agent-factory/src/wave/wave-review.ts`](../wave/wave-review.ts.md)
- [`packages/agent-factory/src/wave/wave-sync.ts`](../wave/wave-sync.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](../wave/wave-task-steps.ts.md)
- [`packages/agent-factory/src/workspace/config-form.ts`](../workspace/config-form.ts.md)
- [`packages/agent-factory/src/workspace/workspace-land.ts`](../workspace/workspace-land.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review-runner.ts`](../workspace/workspace-review-runner.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review.ts`](../workspace/workspace-review.ts.md)
- [`packages/agent-factory/src/workspace/workspace-sync.ts`](../workspace/workspace-sync.ts.md)
- [`packages/agent-factory/src/workspace/workspaces.ts`](../workspace/workspaces.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`git`](#interface-git) | function | ×53 | ×209 | Stdout of `git &lt;args>` in `cwd`, trimmed. Throws with the end of the output when git fails, with the exit code when it… | `packages/agent-factory/src/base/git.ts:34-42` |
| [`isAncestor`](#interface-isAncestor) | function | ×17 | ×34 | Whether `ancestor` is an ancestor of (or is) `commit`. Throws when git fails otherwise. | `packages/agent-factory/src/base/git.ts:306-310` |
| [`primaryCheckout`](#interface-primaryCheckout) | function | ×14 | ×22 | Primary checkout of the repository `cwd` belongs to, and its git directory (where the merge lock lives). | `packages/agent-factory/src/base/git.ts:223-226` |
| [`nulList`](#interface-nulList) | function | ×10 | ×13 |  | `packages/agent-factory/src/base/git.ts:61-63` |
| [`snapshotTree`](#interface-snapshotTree) | function | ×7 | ×8 | Tree id of the working tree of `root` as it is now: tracked and untracked files, ignored ones left out; under… | `packages/agent-factory/src/base/git.ts:252-270` |
| [`checkedOutBranch`](#interface-checkedOutBranch) | function | ×6 | ×6 | The short name of the branch checked out in `cwd`: a linked worktree answers its own. | `packages/agent-factory/src/base/git.ts:54-59` |
| [`isCommitPresent`](#interface-isCommitPresent) | function | ×6 | ×9 | Whether the repository still has `commit`, a hash or a ref. | `packages/agent-factory/src/base/git.ts:323-325` |
| [`snapshotCommit`](#interface-snapshotCommit) | function | ×6 | ×7 | The working tree of `root` (`snapshotTree`) as a commit on HEAD; no branch, index or file is touched. | `packages/agent-factory/src/base/git.ts:273-277` |
| [`treeDiff`](#interface-treeDiff) | function | ×6 | ×8 | The tree `tree` (`snapshotTree`: untracked files included) against `base`. `LOCKFILES` go last in the patch. | `packages/agent-factory/src/base/git.ts:448-460` |
| [`TaskDiff`](#interface-TaskDiff) | interface | ×5 | ×12 |  | `packages/agent-factory/src/base/git.ts:438-445` |
| [`mergeTrees`](#interface-mergeTrees) | function | ×5 | ×10 | `git merge-tree --write-tree` of `theirs` onto `ours` from `base` (commits or trees): the tree and the conflicting… | `packages/agent-factory/src/base/git.ts:135-142` |
| [`removeWorktree`](#interface-removeWorktree) | function | ×5 | ×7 | Removes the worktree `path` of `repo` whatever it holds: its package snapshots, its folder (also one git left behind)… | `packages/agent-factory/src/base/git.ts:574-582` |
| [`taskBase`](#interface-taskBase) | function | ×5 | ×10 | The commit the task's own change sits on: its stack commit, else the merge base of HEAD and its target branch. What is… | `packages/agent-factory/src/base/git.ts:381-388` |
| [`CONFIG_PATH`](#interface-CONFIG_PATH) | constant | ×4 | ×23 | The factory's configuration of a repository, read from its commits (`config.ts`). | `packages/agent-factory/src/base/git.ts:28` |
| [`abortLeftoverRebase`](#interface-abortLeftoverRebase) | function | ×4 | ×5 | Aborts a rebase that a killed merge left behind in `root`. `exec` must be one a cancel does not stop. | `packages/agent-factory/src/base/git.ts:433-436` |
| [`mergeCommit`](#interface-mergeCommit) | function | ×4 | ×4 | The commit merging `theirs` into `ours` (first parent `ours`), built without a worktree; null with the conflicting… | `packages/agent-factory/src/base/git.ts:149-153` |
| [`worktreeChanges`](#interface-worktreeChanges) | function | ×4 | ×8 | True when tracked files in `root` differ from HEAD, staged or not; with `untracked`, also untracked files that are not… | `packages/agent-factory/src/base/git.ts:423-425` |
| [`assertCheckoutReady`](#interface-assertCheckoutReady) | function | ×3 | ×4 | Throws unless `root` is on `branch` with no merge, cherry-pick, revert or rebase in progress. | `packages/agent-factory/src/base/git.ts:404-410` |
| [`conflictMarkerFiles`](#interface-conflictMarkerFiles) | function | ×3 | ×4 | The files of `base..head` whose added lines hold a merge's conflict markers, sorted: `git diff --check` reports a… | `packages/agent-factory/src/base/git.ts:489-500` |
| [`heldTargetCommit`](#interface-heldTargetCommit) | function | ×3 | ×3 | The latest commit of the target branch that `head` holds. | `packages/agent-factory/src/base/git.ts:331-333` |
| [`mergePreferringOurs`](#interface-mergePreferringOurs) | function | ×3 | ×3 | The tree of `theirs` merged into the commit `ours` from `mergeBase` (as in `mergeTrees`), without a conflict: `ours`'… | `packages/agent-factory/src/base/git.ts:210-213` |
| [`worktreePath`](#interface-worktreePath) | function | ×3 | ×3 | Where a worktree named `name` of `repo` lies when `agent-worktree` does not choose. | `packages/agent-factory/src/base/git.ts:590-592` |
| [`CHANGELOG_FILE`](#interface-CHANGELOG_FILE) | constant | ×2 | ×5 | The changelog a landing writes into its commit. | `packages/agent-factory/src/base/git.ts:25` |
| [`changedTree`](#interface-changedTree) | function | ×2 | ×3 | The tree of `source` (a commit or tree) with `change` made to it in a scratch index: no worktree, index or branch is… | `packages/agent-factory/src/base/git.ts:159-169` |
| [`commitSubjects`](#interface-commitSubjects) | function | ×2 | ×2 | The subjects of `base..tip`'s commits on `files` as bullets, at most `SUBJECTS_SHOWN`. | `packages/agent-factory/src/base/git.ts:298-303` |
| [`factoryPackageDir`](#interface-factoryPackageDir) | function | ×2 | ×5 | The folder of the factory's package in `commit` of `repo`: the nearest package.json up to two folders deep named… | `packages/agent-factory/src/base/git.ts:72-87` |
| [`patchSections`](#interface-patchSections) | function | ×2 | ×4 | The file sections of a `git diff` patch with the path each names (`diff --git a/&lt;path> b/&lt;path>`), in order. | `packages/agent-factory/src/base/git.ts:463-470` |
| [`rebaseInProgress`](#interface-rebaseInProgress) | function | ×2 | ×4 | The conflicting (unmerged) files of a rebase in progress in `root`, or null when no rebase is in progress. | `packages/agent-factory/src/base/git.ts:413-417` |
| [`releasedDirs`](#interface-releasedDirs) | function | ×2 | ×2 | The folders the factory in `packageDir` runs on, as `commit` declares them: its own and those of its `workspace:*`… | `packages/agent-factory/src/base/git.ts:114-129` |
| [`stackBase`](#interface-stackBase) | function | ×2 | ×2 | The stack commit the task's own change sits on (`stackInHistory`): it holds predecessors' changes that are not the… | `packages/agent-factory/src/base/git.ts:355-360` |
| [`stackInHistory`](#interface-stackInHistory) | function | ×2 | ×3 | The stack commit the task started on (`baseSha`) while it is in HEAD's history and not on the target, also after the… | `packages/agent-factory/src/base/git.ts:339-349` |
| [`targetMoved`](#interface-targetMoved) | function | ×2 | ×3 | Whether the target branch holds commits the task branch does not build on yet. | `packages/agent-factory/src/base/git.ts:391-393` |
| [`worktreeChangedPaths`](#interface-worktreeChangedPaths) | function | ×2 | ×2 | The paths that differ between `base` and the working tree of `root` (`snapshotTree`: untracked files included). | `packages/agent-factory/src/base/git.ts:478-480` |
| [`LOCKFILES`](#interface-LOCKFILES) | constant | ×1 | ×1 | Lockfiles: their bodies are noise in a review and go last in a patch. A change to one makes a merge run… | `packages/agent-factory/src/base/git.ts:31` |
| [`TaskGit`](#interface-TaskGit) | type | ×1 | ×1 |  | `packages/agent-factory/src/base/git.ts:220` |
| [`addAllArgs`](#interface-addAllArgs) | function | ×1 | ×1 | `git add -A` arguments that leave out untracked nested repositories: one without a commit makes `add` fail, one with a… | `packages/agent-factory/src/base/git.ts:232-235` |
| [`changeId`](#interface-changeId) | function | ×1 | ×1 | The patch id of `tree` against `base` (`git patch-id --stable`): the same for the same change whatever `base` is, so a… | `packages/agent-factory/src/base/git.ts:506-511` |
| [`commitTitlesIfPresent`](#interface-commitTitlesIfPresent) | function | ×1 | ×1 | The short hash and subject line of each of `commits` (full hashes) still in the repository, by full hash: at most one… | `packages/agent-factory/src/base/git.ts:551-559` |
| [`diffFileCounts`](#interface-diffFileCounts) | function | ×1 | ×2 | Added and removed lines per changed path of `tree` against `base`, no renames. | `packages/agent-factory/src/base/git.ts:521-527` |
| [`diffFileCountsIfPresent`](#interface-diffFileCountsIfPresent) | function | ×1 | ×2 | `diffFileCounts`, or null when the repository, `base` or `tree` is gone. | `packages/agent-factory/src/base/git.ts:545-548` |
| [`diffPaths`](#interface-diffPaths) | function | ×1 | ×1 | The paths that differ between `base` and `tree`, in git's (byte-sorted) order. A rename lists both of its paths. | `packages/agent-factory/src/base/git.ts:473-475` |
| [`holdsFile`](#interface-holdsFile) | function | ×1 | ×3 | Whether `source` (a commit or tree) holds the file `path`. | `packages/agent-factory/src/base/git.ts:216-218` |
| [`localBranches`](#interface-localBranches) | function | ×1 | ×1 | The names of the repository's local branches. | `packages/agent-factory/src/base/git.ts:45-48` |
| [`mergeWithMarkers`](#interface-mergeWithMarkers) | function | ×1 | ×3 | A commit on `ours`, its only parent, of `theirs` merged in with the conflict markers left, and the conflicting files. A… | `packages/agent-factory/src/base/git.ts:194-199` |
| [`mergedTreeWithConfigOf`](#interface-mergedTreeWithConfigOf) | function | ×1 | ×2 | The tree to commit of a merge with conflicts (`mergeTrees`): `factory.yaml`, when it conflicts, whole as `side` (a… | `packages/agent-factory/src/base/git.ts:185-188` |
| [`removeUntracked`](#interface-removeUntracked) | function | ×1 | ×1 | Deletes the untracked files of `root` that are not ignored. Never `-x`: ignored files (caches, deps) stay. | `packages/agent-factory/src/base/git.ts:428-430` |
| [`sharedCommit`](#interface-sharedCommit) | function | ×1 | ×2 | The latest commit both hold; null when their histories share none, as after a rewrite of one. | `packages/agent-factory/src/base/git.ts:313-320` |
| [`targetMergeBase`](#interface-targetMergeBase) | function | ×1 | ×1 | What `head` and its target are merged from, a commit or a tree: their merge base, with the changes of a stack commit in… | `packages/agent-factory/src/base/git.ts:367-373` |
| [`taskGit`](#interface-taskGit) | function | ×1 | ×1 | The task's git identity. Throws when `cwd` is not the root of a linked git worktree on a branch with at least one… | `packages/agent-factory/src/base/git.ts:284-295` |
| [`FileCounts`](#interface-FileCounts) | interface | ×0 | ×0 |  | `packages/agent-factory/src/base/git.ts:513-518` |
| [`dropPackageSnapshots`](#interface-dropPackageSnapshots) | function | ×0 | ×0 | Deletes the package snapshots of the worktree `path` (btrfs subvolumes, `agent-subvol` when on PATH), for a caller that… | `packages/agent-factory/src/base/git.ts:565-567` |
| [`treeWithFileOf`](#interface-treeWithFileOf) | function | ×0 | ×0 | `tree` with the file `path` as `source` (a commit or tree) holds it, without the file when `source` has none. | `packages/agent-factory/src/base/git.ts:172-179` |
| [`treeWithPathsOf`](#interface-treeWithPathsOf) | function | ×0 | ×0 | `tree` with `paths` as `commit` has them, deleted ones included. | `packages/agent-factory/src/base/git.ts:202-204` |

<a id="interface-git"></a>

**`git`** · `packages/agent-factory/src/base/git.ts:34-42` · function · ×53 files · ×209 uses

```ts
export async function git(exec: Exec, cwd: string, args: string[], env?: Record<string, string>): Promise<string>
```

Stdout of `git <args>` in `cwd`, trimmed. Throws with the end of the output when git fails, with the exit code when it printed nothing.

<a id="interface-isAncestor"></a>

**`isAncestor`** · `packages/agent-factory/src/base/git.ts:306-310` · function · ×17 files · ×34 uses

```ts
export async function isAncestor(exec: Exec, root: string, ancestor: string, commit: string): Promise<boolean>
```

Whether `ancestor` is an ancestor of (or is) `commit`. Throws when git fails otherwise.

<a id="interface-primaryCheckout"></a>

**`primaryCheckout`** · `packages/agent-factory/src/base/git.ts:223-226` · function · ×14 files · ×22 uses

```ts
export async function primaryCheckout(exec: Exec, cwd: string): Promise<{ primary: string; gitDir: string }>
```

Primary checkout of the repository `cwd` belongs to, and its git directory (where the merge lock lives).

<a id="interface-nulList"></a>

**`nulList`** · `packages/agent-factory/src/base/git.ts:61-63` · function · ×10 files · ×13 uses

```ts
export function nulList(text: string): string[]
```

<a id="interface-snapshotTree"></a>

**`snapshotTree`** · `packages/agent-factory/src/base/git.ts:252-270` · function · ×7 files · ×8 uses

```ts
export async function snapshotTree(exec: Exec, root: string, { trackedOnly = false } = {}): Promise<string>
```

Tree id of the working tree of `root` as it is now: tracked and untracked files, ignored ones left out; under
`trackedOnly` exactly the files of its index, one deleted only on disk as staged. Staged in a scratch copy of its index: the checkout's own index stays as it is.

<a id="interface-checkedOutBranch"></a>

**`checkedOutBranch`** · `packages/agent-factory/src/base/git.ts:54-59` · function · ×6 files · ×6 uses

```ts
export async function checkedOutBranch(exec: Exec, cwd: string | undefined): Promise<string>
```

The short name of the branch checked out in `cwd`: a linked worktree answers its own.

<a id="interface-isCommitPresent"></a>

**`isCommitPresent`** · `packages/agent-factory/src/base/git.ts:323-325` · function · ×6 files · ×9 uses

```ts
export async function isCommitPresent(exec: Exec, root: string, commit: string): Promise<boolean>
```

Whether the repository still has `commit`, a hash or a ref.

<a id="interface-snapshotCommit"></a>

**`snapshotCommit`** · `packages/agent-factory/src/base/git.ts:273-277` · function · ×6 files · ×7 uses

```ts
export async function snapshotCommit(exec: Exec, root: string, message: string, options?: { trackedOnly: boolean }): Promise<string>
```

The working tree of `root` (`snapshotTree`) as a commit on HEAD; no branch, index or file is touched.

<a id="interface-treeDiff"></a>

**`treeDiff`** · `packages/agent-factory/src/base/git.ts:448-460` · function · ×6 files · ×8 uses

```ts
export async function treeDiff(exec: Exec, root: string, base: string, tree: string): Promise<TaskDiff>
```

The tree `tree` (`snapshotTree`: untracked files included) against `base`. `LOCKFILES` go last in the patch.

<a id="interface-TaskDiff"></a>

**`TaskDiff`** · `packages/agent-factory/src/base/git.ts:438-445` · interface · ×5 files · ×12 uses

```ts
export interface TaskDiff
```

<a id="interface-mergeTrees"></a>

**`mergeTrees`** · `packages/agent-factory/src/base/git.ts:135-142` · function · ×5 files · ×10 uses

```ts
export async function mergeTrees(exec: Exec, cwd: string, base: string | null, ours: string, theirs: string, { prefersOurs = false } = {}): Promise<{ tree: string; conflicts: string[] }>
```

`git merge-tree --write-tree` of `theirs` onto `ours` from `base` (commits or trees): the tree and the conflicting
paths. A `base` of null is every merge base git finds. `prefersOurs` takes `ours` where lines conflict.

<a id="interface-removeWorktree"></a>

**`removeWorktree`** · `packages/agent-factory/src/base/git.ts:574-582` · function · ×5 files · ×7 uses

```ts
export async function removeWorktree(exec: Exec, repo: string, path: string): Promise<void>
```

Removes the worktree `path` of `repo` whatever it holds: its package snapshots, its folder (also one git left behind)
and git's note of it. A path that does not exist is no error; throws when the folder or the note stays.
- Refuses a repository's main working tree (its `.git` is a directory): the folder would go with its repository

<a id="interface-taskBase"></a>

**`taskBase`** · `packages/agent-factory/src/base/git.ts:381-388` · function · ×5 files · ×10 uses

```ts
export async function taskBase(exec: Exec, root: string, task: TaskBaseInput, head = "HEAD"): Promise<string>
```

The commit the task's own change sits on: its stack commit, else the merge base of HEAD and its target branch. What
is in it is not the task's. The diff is taken against it, and `factory.yaml` and the role prompts are read from it.
A conflict task's merge base gets `mergesIn` merged in with its markers: what that commit brought is no change of the
task, also once its branch left the commit it started on.

<a id="interface-CONFIG_PATH"></a>

**`CONFIG_PATH`** · `packages/agent-factory/src/base/git.ts:28` · constant · ×4 files · ×23 uses

```ts
export const CONFIG_PATH
```

The factory's configuration of a repository, read from its commits (`config.ts`).

<a id="interface-abortLeftoverRebase"></a>

**`abortLeftoverRebase`** · `packages/agent-factory/src/base/git.ts:433-436` · function · ×4 files · ×5 uses

```ts
export async function abortLeftoverRebase(exec: Exec, root: string): Promise<void>
```

Aborts a rebase that a killed merge left behind in `root`. `exec` must be one a cancel does not stop.

<a id="interface-mergeCommit"></a>

**`mergeCommit`** · `packages/agent-factory/src/base/git.ts:149-153` · function · ×4 files · ×4 uses

```ts
export async function mergeCommit(exec: Exec, cwd: string, ours: string, theirs: string, message: string, mergeBase?: string): Promise<{ commit: string | null; conflicts: string[] }>
```

The commit merging `theirs` into `ours` (first parent `ours`), built without a worktree; null with the conflicting
paths. `mergeBase` (a commit or tree) replaces the merge bases git finds: two branches that both merged the same others
have several, and one of them alone would show changes both sides hold as conflicts.

<a id="interface-worktreeChanges"></a>

**`worktreeChanges`** · `packages/agent-factory/src/base/git.ts:423-425` · function · ×4 files · ×8 uses

```ts
export async function worktreeChanges(exec: Exec, root: string, untracked: boolean): Promise<boolean>
```

True when tracked files in `root` differ from HEAD, staged or not; with `untracked`, also untracked files that are not
ignored (explicit: porcelain follows `status.showUntrackedFiles` and `git clean` does not).

<a id="interface-assertCheckoutReady"></a>

**`assertCheckoutReady`** · `packages/agent-factory/src/base/git.ts:404-410` · function · ×3 files · ×4 uses

```ts
export async function assertCheckoutReady(exec: Exec, root: string, branch: string): Promise<void>
```

Throws unless `root` is on `branch` with no merge, cherry-pick, revert or rebase in progress.

<a id="interface-conflictMarkerFiles"></a>

**`conflictMarkerFiles`** · `packages/agent-factory/src/base/git.ts:489-500` · function · ×3 files · ×4 uses

```ts
export async function conflictMarkerFiles(exec: Exec, root: string, base: string, head: string): Promise<string[]>
```

The files of `base..head` whose added lines hold a merge's conflict markers, sorted: `git diff --check` reports a
marker line and the file at `head` opens a conflict (`<<<<<<<`). A lone `=======` (a setext heading) is no conflict.

<a id="interface-heldTargetCommit"></a>

**`heldTargetCommit`** · `packages/agent-factory/src/base/git.ts:331-333` · function · ×3 files · ×3 uses

```ts
export function heldTargetCommit(exec: Exec, root: string, { mainBranch }: Pick<TaskGit, "mainBranch">, head = "HEAD"): Promise<string>
```

The latest commit of the target branch that `head` holds.

<a id="interface-mergePreferringOurs"></a>

**`mergePreferringOurs`** · `packages/agent-factory/src/base/git.ts:210-213` · function · ×3 files · ×3 uses

```ts
export async function mergePreferringOurs(exec: Exec, repo: string, mergeBase: string | null, ours: string, theirs: string): Promise<string>
```

The tree of `theirs` merged into the commit `ours` from `mergeBase` (as in `mergeTrees`), without a conflict: `ours`' lines where both
conflict, and `ours`' whole file where one side deleted it, which preferring lines does not settle.

<a id="interface-worktreePath"></a>

**`worktreePath`** · `packages/agent-factory/src/base/git.ts:590-592` · function · ×3 files · ×3 uses

```ts
export function worktreePath(repo: string, name: string): string
```

Where a worktree named `name` of `repo` lies when `agent-worktree` does not choose.

<a id="interface-CHANGELOG_FILE"></a>

**`CHANGELOG_FILE`** · `packages/agent-factory/src/base/git.ts:25` · constant · ×2 files · ×5 uses

```ts
export const CHANGELOG_FILE
```

The changelog a landing writes into its commit.

<a id="interface-changedTree"></a>

**`changedTree`** · `packages/agent-factory/src/base/git.ts:159-169` · function · ×2 files · ×3 uses

```ts
export async function changedTree(exec: Exec, repo: string, source: string, change: (env: Record<string, string>, scratchDir: string) => Promise<unknown>): Promise<string>
```

The tree of `source` (a commit or tree) with `change` made to it in a scratch index: no worktree, index or branch is
touched. `change` runs git with `env`; `scratchDir` is removed afterwards.

<a id="interface-commitSubjects"></a>

**`commitSubjects`** · `packages/agent-factory/src/base/git.ts:298-303` · function · ×2 files · ×2 uses

```ts
export async function commitSubjects(exec: Exec, repo: string, base: string, tip: string, files: readonly string[]): Promise<string>
```

The subjects of `base..tip`'s commits on `files` as bullets, at most `SUBJECTS_SHOWN`.

<a id="interface-factoryPackageDir"></a>

**`factoryPackageDir`** · `packages/agent-factory/src/base/git.ts:72-87` · function · ×2 files · ×5 uses

```ts
export async function factoryPackageDir(exec: Exec, repo: string, commit: string): Promise<string>
```

The folder of the factory's package in `commit` of `repo`: the nearest package.json up to two folders deep named
`agent-factory` (a monorepo, e.g. `packages/agent-factory`), else `""`: the repository's root is the factory.

<a id="interface-patchSections"></a>

**`patchSections`** · `packages/agent-factory/src/base/git.ts:463-470` · function · ×2 files · ×4 uses

```ts
export function patchSections(patch: string): { path: string; text: string }[]
```

The file sections of a `git diff` patch with the path each names (`diff --git a/<path> b/<path>`), in order.

<a id="interface-rebaseInProgress"></a>

**`rebaseInProgress`** · `packages/agent-factory/src/base/git.ts:413-417` · function · ×2 files · ×4 uses

```ts
export async function rebaseInProgress(exec: Exec, root: string): Promise<string[] | null>
```

The conflicting (unmerged) files of a rebase in progress in `root`, or null when no rebase is in progress.

<a id="interface-releasedDirs"></a>

**`releasedDirs`** · `packages/agent-factory/src/base/git.ts:114-129` · function · ×2 files · ×2 uses

```ts
export async function releasedDirs(exec: Exec, repo: string, commit: string, packageDir: string): Promise<string[]>
```

The folders the factory in `packageDir` runs on, as `commit` declares them: its own and those of its `workspace:*`
dependencies, and theirs in turn. Only `.` when the factory is the repository's root.

<a id="interface-stackBase"></a>

**`stackBase`** · `packages/agent-factory/src/base/git.ts:355-360` · function · ×2 files · ×2 uses

```ts
export async function stackBase(exec: Exec, root: string, task: TaskBaseInput, head = "HEAD"): Promise<string | null>
```

The stack commit the task's own change sits on (`stackInHistory`): it holds predecessors' changes that are not the
task's. Null once a merge brought in target commits it does not hold: the change then sits on those.

<a id="interface-stackInHistory"></a>

**`stackInHistory`** · `packages/agent-factory/src/base/git.ts:339-349` · function · ×2 files · ×3 uses

```ts
export async function stackInHistory(exec: Exec, root: string, task: TaskBaseInput, head = "HEAD"): Promise<string | null>
```

The stack commit the task started on (`baseSha`) while it is in HEAD's history and not on the target, also after the
target was merged into the branch. Null otherwise, also once rebased off it or pruned.

<a id="interface-targetMoved"></a>

**`targetMoved`** · `packages/agent-factory/src/base/git.ts:391-393` · function · ×2 files · ×3 uses

```ts
export async function targetMoved(exec: Exec, root: string, task: Pick<TaskGit, "mainBranch">): Promise<boolean>
```

Whether the target branch holds commits the task branch does not build on yet.

<a id="interface-worktreeChangedPaths"></a>

**`worktreeChangedPaths`** · `packages/agent-factory/src/base/git.ts:478-480` · function · ×2 files · ×2 uses

```ts
export async function worktreeChangedPaths(exec: Exec, root: string, base: string): Promise<string[]>
```

The paths that differ between `base` and the working tree of `root` (`snapshotTree`: untracked files included).

<a id="interface-LOCKFILES"></a>

**`LOCKFILES`** · `packages/agent-factory/src/base/git.ts:31` · constant · ×1 files · ×1 uses

```ts
export const LOCKFILES
```

Lockfiles: their bodies are noise in a review and go last in a patch. A change to one makes a merge run `hooks.after_merge`.

<a id="interface-TaskGit"></a>

**`TaskGit`** · `packages/agent-factory/src/base/git.ts:220` · type · ×1 files · ×1 uses

```ts
export type TaskGit
```

<a id="interface-addAllArgs"></a>

**`addAllArgs`** · `packages/agent-factory/src/base/git.ts:232-235` · function · ×1 files · ×1 uses

```ts
export async function addAllArgs(exec: Exec, root: string, env?: Record<string, string>): Promise<string[]>
```

`git add -A` arguments that leave out untracked nested repositories: one without a commit makes `add` fail, one
with a commit would be staged as a gitlink. Git lists both with a trailing slash.

<a id="interface-changeId"></a>

**`changeId`** · `packages/agent-factory/src/base/git.ts:506-511` · function · ×1 files · ×1 uses

```ts
export async function changeId(exec: Exec, root: string, base: string, tree: string): Promise<string>
```

The patch id of `tree` against `base` (`git patch-id --stable`): the same for the same change whatever `base` is,
so a rebase without conflict keeps it.

<a id="interface-commitTitlesIfPresent"></a>

**`commitTitlesIfPresent`** · `packages/agent-factory/src/base/git.ts:551-559` · function · ×1 files · ×1 uses

```ts
export async function commitTitlesIfPresent(exec: Exec, root: string, commits: readonly string[]): Promise<Map<string, { hash: string; title: string }>>
```

The short hash and subject line of each of `commits` (full hashes) still in the repository, by full hash: at most one git spawn.

<a id="interface-diffFileCounts"></a>

**`diffFileCounts`** · `packages/agent-factory/src/base/git.ts:521-527` · function · ×1 files · ×2 uses

```ts
export async function diffFileCounts(exec: Exec, root: string, base: string, tree: string): Promise<FileCounts[]>
```

Added and removed lines per changed path of `tree` against `base`, no renames.

<a id="interface-diffFileCountsIfPresent"></a>

**`diffFileCountsIfPresent`** · `packages/agent-factory/src/base/git.ts:545-548` · function · ×1 files · ×2 uses

```ts
export async function diffFileCountsIfPresent(exec: Exec, root: string, base: string, tree: string): Promise<FileCounts[] | null>
```

`diffFileCounts`, or null when the repository, `base` or `tree` is gone.

<a id="interface-diffPaths"></a>

**`diffPaths`** · `packages/agent-factory/src/base/git.ts:473-475` · function · ×1 files · ×1 uses

```ts
export async function diffPaths(exec: Exec, root: string, base: string, tree: string): Promise<string[]>
```

The paths that differ between `base` and `tree`, in git's (byte-sorted) order. A rename lists both of its paths.

<a id="interface-holdsFile"></a>

**`holdsFile`** · `packages/agent-factory/src/base/git.ts:216-218` · function · ×1 files · ×3 uses

```ts
export async function holdsFile(exec: Exec, repo: string, source: string, path: string): Promise<boolean>
```

Whether `source` (a commit or tree) holds the file `path`.

<a id="interface-localBranches"></a>

**`localBranches`** · `packages/agent-factory/src/base/git.ts:45-48` · function · ×1 files · ×1 uses

```ts
export async function localBranches(exec: Exec, cwd: string): Promise<string[]>
```

The names of the repository's local branches.

<a id="interface-mergeWithMarkers"></a>

**`mergeWithMarkers`** · `packages/agent-factory/src/base/git.ts:194-199` · function · ×1 files · ×3 uses

```ts
export async function mergeWithMarkers(exec: Exec, repo: string, ours: string, theirs: string, mergeBase: string | null = null): Promise<{ commit: string; conflicts: string[] }>
```

A commit on `ours`, its only parent, of `theirs` merged in with the conflict markers left, and the conflicting files.
A `factory.yaml` in conflict is `ours`' whole. `mergeBase` as in `mergeTrees`.

<a id="interface-mergedTreeWithConfigOf"></a>

**`mergedTreeWithConfigOf`** · `packages/agent-factory/src/base/git.ts:185-188` · function · ×1 files · ×2 uses

```ts
export async function mergedTreeWithConfigOf(exec: Exec, repo: string, merged: { tree: string; conflicts: string[] }, side: string): Promise<string>
```

The tree to commit of a merge with conflicts (`mergeTrees`): `factory.yaml`, when it conflicts, whole as `side` (a commit)
holds it, absent when `side` has none; every other file keeps its markers.

<a id="interface-removeUntracked"></a>

**`removeUntracked`** · `packages/agent-factory/src/base/git.ts:428-430` · function · ×1 files · ×1 uses

```ts
export async function removeUntracked(exec: Exec, root: string): Promise<void>
```

Deletes the untracked files of `root` that are not ignored. Never `-x`: ignored files (caches, deps) stay.

<a id="interface-sharedCommit"></a>

**`sharedCommit`** · `packages/agent-factory/src/base/git.ts:313-320` · function · ×1 files · ×2 uses

```ts
export async function sharedCommit(exec: Exec, root: string, one: string, other: string): Promise<string | null>
```

The latest commit both hold; null when their histories share none, as after a rewrite of one.

<a id="interface-targetMergeBase"></a>

**`targetMergeBase`** · `packages/agent-factory/src/base/git.ts:367-373` · function · ×1 files · ×1 uses

```ts
export async function targetMergeBase(exec: Exec, root: string, task: TaskBaseInput, head = "HEAD"): Promise<string>
```

What `head` and its target are merged from, a commit or a tree: their merge base, with the changes of a stack commit
in `head`'s history on top, the target's lines where both conflict. Against it the stack's changes are no change of
the branch, so only what the target itself holds of them stays.

<a id="interface-taskGit"></a>

**`taskGit`** · `packages/agent-factory/src/base/git.ts:284-295` · function · ×1 files · ×1 uses

```ts
export async function taskGit(exec: Exec, cwd: string, target: string): Promise<TaskGit>
```

The task's git identity. Throws when `cwd` is not the root of a linked git worktree on a branch with at least one
commit, or the branch it merges into (`target`, `settings.branch`) does not exist. A task never runs in the
repository's main checkout: that tree is the user's.

<a id="interface-FileCounts"></a>

**`FileCounts`** · `packages/agent-factory/src/base/git.ts:513-518` · interface · ×0 files · ×0 uses

```ts
export interface FileCounts
```

<a id="interface-dropPackageSnapshots"></a>

**`dropPackageSnapshots`** · `packages/agent-factory/src/base/git.ts:565-567` · function · ×0 files · ×0 uses

```ts
export async function dropPackageSnapshots(exec: Exec, path: string): Promise<void>
```

Deletes the package snapshots of the worktree `path` (btrfs subvolumes, `agent-subvol` when on PATH), for a caller
that removes the worktree next: one call each, where `git worktree remove` deletes every file of them.

<a id="interface-treeWithFileOf"></a>

**`treeWithFileOf`** · `packages/agent-factory/src/base/git.ts:172-179` · function · ×0 files · ×0 uses

```ts
export async function treeWithFileOf(exec: Exec, repo: string, tree: string, source: string, path: string): Promise<string>
```

`tree` with the file `path` as `source` (a commit or tree) holds it, without the file when `source` has none.

<a id="interface-treeWithPathsOf"></a>

**`treeWithPathsOf`** · `packages/agent-factory/src/base/git.ts:202-204` · function · ×0 files · ×0 uses

```ts
export async function treeWithPathsOf(exec: Exec, repo: string, tree: string, commit: string, paths: readonly string[]): Promise<string>
```

`tree` with `paths` as `commit` has them, deleted ones included.
