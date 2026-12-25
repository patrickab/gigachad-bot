# `packages/agent-factory/src/central/sync.ts`

How a central branch follows its target (contracts central-branch and target-sync), deterministic and without a model.

## Directory

- [`packages/agent-factory/src/central/`](../central.md)

## Imports

- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](../base/spawn.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/central/central.ts`](central.ts.md)
- [`packages/agent-factory/src/central/proof.ts`](proof.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/merge.ts`](../task/merge.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)

## Imported by

- [`packages/agent-factory/src/central/central.ts`](central.ts.md)
- [`packages/agent-factory/src/central/land.ts`](land.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`targetMoved`](#interface-targetMoved) | function | ×10 | ×11 | Starts the detached run of `syncDependents` for `target` of the repository `cwd` lies in; a failure is only logged.… | `packages/agent-factory/src/central/sync.ts:270-282` |
| [`SyncHooks`](#interface-SyncHooks) | interface | ×5 | ×4 | What a kind hands in for its central branches. | `packages/agent-factory/src/central/sync.ts:185-198` |
| [`SyncRecords`](#interface-SyncRecords) | interface | ×5 | ×7 | What only the records of waves and plans tell of commits; they lie in higher areas, so the caller hands it in. | `packages/agent-factory/src/central/sync.ts:287-291` |
| [`syncCentral`](#interface-syncCentral) | function | ×5 | ×5 | Merges the target's tip, or `sourceCommit` of it, into the central branch. | `packages/agent-factory/src/central/sync.ts:57-59` |
| [`tipOf`](#interface-tipOf) | function | ×5 | ×9 | The commit `branch` of `repo` points at. | `packages/agent-factory/src/central/sync.ts:37-39` |
| [`affectedFiles`](#interface-affectedFiles) | function | ×4 | ×4 | The changed files that matter to the touched ones, sorted: changed ∩ touched, plus each changed file a touched file… | `packages/agent-factory/src/central/sync.ts:307-314` |
| [`changedFiles`](#interface-changedFiles) | function | ×4 | ×4 | Files `from..to` changes, sorted. | `packages/agent-factory/src/central/sync.ts:294-296` |
| [`syncMessage`](#interface-syncMessage) | function | ×4 | ×3 | The message of an affected sync: `conflicts` first (resolving them comes before one's own work), the waves merged in… | `packages/agent-factory/src/central/sync.ts:329-341` |
| [`syncMoveError`](#interface-syncMoveError) | function | ×3 | ×2 |  | `packages/agent-factory/src/central/sync.ts:61-63` |
| [`touchedFiles`](#interface-touchedFiles) | function | ×3 | ×2 | Files changed since `base` in `root`: committed plus uncommitted (tracked and untracked), sorted. | `packages/agent-factory/src/central/sync.ts:299-301` |
| [`commitConflicts`](#interface-commitConflicts) | function | ×2 | ×1 | The files in which the commits of the worktree's HEAD conflict with `commit`, sorted. | `packages/agent-factory/src/central/sync.ts:125-128` |
| [`markedFiles`](#interface-markedFiles) | function | ×2 | ×2 | The files of the worktree that hold conflict markers HEAD does not, sorted. | `packages/agent-factory/src/central/sync.ts:120-122` |
| [`syncDependents`](#interface-syncDependents) | function | ×2 | ×1 | Offers what lands on `target` its green tip, then what lands on those whatever tip that leaves, recursively. | `packages/agent-factory/src/central/sync.ts:214-223` |
| [`syncWorktree`](#interface-syncWorktree) | function | ×2 | ×1 | Merges `commit` into the worktree `root`; null when HEAD holds it already, conflicts with it or a git operation is in… | `packages/agent-factory/src/central/sync.ts:154-173` |
| [`SyncRun`](#interface-SyncRun) | interface | ×1 | ×0 |  | `packages/agent-factory/src/central/sync.ts:200-206` |
| [`SYNC_DIFF_LINES`](#interface-SYNC_DIFF_LINES) | constant | ×0 | ×0 | Lines of diff one sync message shows at most, over all its files. | `packages/agent-factory/src/central/sync.ts:32` |
| [`SyncMessageInput`](#interface-SyncMessageInput) | interface | ×0 | ×0 |  | `packages/agent-factory/src/central/sync.ts:316-322` |
| [`SyncProof`](#interface-SyncProof) | interface | ×0 | ×0 | What a look that starts at the target needs to tell whether its tip is green. | `packages/agent-factory/src/central/sync.ts:44-50` |
| [`WorktreeSync`](#interface-WorktreeSync) | interface | ×0 | ×0 |  | `packages/agent-factory/src/central/sync.ts:136-143` |

<a id="interface-targetMoved"></a>

**`targetMoved`** · `packages/agent-factory/src/central/sync.ts:270-282` · function · ×10 files · ×11 uses

```ts
export async function targetMoved(cwd: string, target: string, env: RunnerEnv = process.env, origin: string | null = null): Promise<void>
```

Starts the detached run of `syncDependents` for `target` of the repository `cwd` lies in; a failure is only logged.
Session `origin` is told of the end of a proof the run starts.

<a id="interface-SyncHooks"></a>

**`SyncHooks`** · `packages/agent-factory/src/central/sync.ts:185-198` · interface · ×5 files · ×4 uses

```ts
export interface SyncHooks
```

What a kind hands in for its central branches.

<a id="interface-SyncRecords"></a>

**`SyncRecords`** · `packages/agent-factory/src/central/sync.ts:287-291` · interface · ×5 files · ×7 uses

```ts
export interface SyncRecords
```

What only the records of waves and plans tell of commits; they lie in higher areas, so the caller hands it in.

<a id="interface-syncCentral"></a>

**`syncCentral`** · `packages/agent-factory/src/central/sync.ts:57-59` · function · ×5 files · ×5 uses

```ts
export async function syncCentral(central: CentralBranch, sourceCommit?: string, proof?: SyncProof): Promise<CentralSync>
```

Merges the target's tip, or `sourceCommit` of it, into the central branch.
- With `proof` only a green commit is merged, else `deferred: "unproven"`; without, the commit as it is
- The caller holds what keeps its agents from writing meanwhile

<a id="interface-tipOf"></a>

**`tipOf`** · `packages/agent-factory/src/central/sync.ts:37-39` · function · ×5 files · ×9 uses

```ts
export function tipOf(repo: string, branch: string): Promise<string>
```

The commit `branch` of `repo` points at.

<a id="interface-affectedFiles"></a>

**`affectedFiles`** · `packages/agent-factory/src/central/sync.ts:307-314` · function · ×4 files · ×4 uses

```ts
export async function affectedFiles(repo: string, commit: string | null, changed: readonly string[], touched: readonly string[]): Promise<string[]>
```

The changed files that matter to the touched ones, sorted: changed ∩ touched, plus each changed file a touched file
imports (repo-map's imports, read at `commit` of `repo`, null = its working tree). Empty = unaffected.

<a id="interface-changedFiles"></a>

**`changedFiles`** · `packages/agent-factory/src/central/sync.ts:294-296` · function · ×4 files · ×4 uses

```ts
export async function changedFiles(cwd: string, from: string, to: string): Promise<string[]>
```

Files `from..to` changes, sorted.

<a id="interface-syncMessage"></a>

**`syncMessage`** · `packages/agent-factory/src/central/sync.ts:329-341` · function · ×4 files · ×3 uses

```ts
export async function syncMessage({ cwd, from, to, files, conflicts }: SyncMessageInput, { servedSpecifications }: Pick<SyncRecords, "servedSpecifications">): Promise<string>
```

The message of an affected sync: `conflicts` first (resolving them comes before one's own work), the waves merged
in `from..to` with the specifications they served, the subjects of the commits touching `files`, then each file's
diff, cut at `SYNC_DIFF_LINES` in total; a file cut or left out is named with the `git diff` that shows it.

<a id="interface-syncMoveError"></a>

**`syncMoveError`** · `packages/agent-factory/src/central/sync.ts:61-63` · function · ×3 files · ×2 uses

```ts
export function syncMoveError({ branch, target }: CentralBranch, output: string): FactoryError
```

<a id="interface-touchedFiles"></a>

**`touchedFiles`** · `packages/agent-factory/src/central/sync.ts:299-301` · function · ×3 files · ×2 uses

```ts
export async function touchedFiles(root: string, base: string): Promise<string[]>
```

Files changed since `base` in `root`: committed plus uncommitted (tracked and untracked), sorted.

<a id="interface-commitConflicts"></a>

**`commitConflicts`** · `packages/agent-factory/src/central/sync.ts:125-128` · function · ×2 files · ×1 uses

```ts
export async function commitConflicts(worktree: string, commit: string): Promise<string[]>
```

The files in which the commits of the worktree's HEAD conflict with `commit`, sorted.

<a id="interface-markedFiles"></a>

**`markedFiles`** · `packages/agent-factory/src/central/sync.ts:120-122` · function · ×2 files · ×2 uses

```ts
export async function markedFiles(worktree: string): Promise<string[]>
```

The files of the worktree that hold conflict markers HEAD does not, sorted.

<a id="interface-syncDependents"></a>

**`syncDependents`** · `packages/agent-factory/src/central/sync.ts:214-223` · function · ×2 files · ×1 uses

```ts
export async function syncDependents(repo: string, target: string, env: RunnerEnv, run: SyncRun): Promise<void>
```

Offers what lands on `target` its green tip, then what lands on those whatever tip that leaves, recursively.
- One run per start branch at a time: a held lock is waited for, never skipped. A wave's runner of an older release
  holds it for a run that reaches no workspace and may have read the tip before this move
- A branch that fails is logged and holds back no other; a failure before any is reached is thrown

<a id="interface-syncWorktree"></a>

**`syncWorktree`** · `packages/agent-factory/src/central/sync.ts:154-173` · function · ×2 files · ×1 uses

```ts
export async function syncWorktree(exec: Exec, root: string, { branch, mainBranch }: Pick<Task, "branch" | "mainBranch">, commit: string): Promise<WorktreeSync | null>
```

Merges `commit` into the worktree `root`; null when HEAD holds it already, conflicts with it or a git operation is in
progress. A merge, never a rebase: the branch's base becomes the synced commit, so its squash stays its own work.
- HEAD becomes a merge commit built without the worktree. A commit never holds markers: when HEAD itself conflicts
  with `commit`, nothing is synced
- The working tree gets `commit` merged into its snapshot (tracked and untracked files; ignored ones untouched):
  uncommitted work is kept, a file both sides changed holds conflict markers. The index is HEAD's afterwards
- All or nothing: a failing step puts back the snapshot and the HEAD before

<a id="interface-SyncRun"></a>

**`SyncRun`** · `packages/agent-factory/src/central/sync.ts:200-206` · interface · ×1 files · ×0 uses

```ts
export interface SyncRun
```

<a id="interface-SYNC_DIFF_LINES"></a>

**`SYNC_DIFF_LINES`** · `packages/agent-factory/src/central/sync.ts:32` · constant · ×0 files · ×0 uses

```ts
export const SYNC_DIFF_LINES
```

Lines of diff one sync message shows at most, over all its files.

<a id="interface-SyncMessageInput"></a>

**`SyncMessageInput`** · `packages/agent-factory/src/central/sync.ts:316-322` · interface · ×0 files · ×0 uses

```ts
export interface SyncMessageInput
```

<a id="interface-SyncProof"></a>

**`SyncProof`** · `packages/agent-factory/src/central/sync.ts:44-50` · interface · ×0 files · ×0 uses

```ts
export interface SyncProof
```

What a look that starts at the target needs to tell whether its tip is green.

<a id="interface-WorktreeSync"></a>

**`WorktreeSync`** · `packages/agent-factory/src/central/sync.ts:136-143` · interface · ×0 files · ×0 uses

```ts
export interface WorktreeSync
```
