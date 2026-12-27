# `packages/agent-factory/src/central-worktree/sync.ts`

How a central branch follows its target and its sources (contracts central-branch, central-sources and target-sync),…

## Directory

- [`packages/agent-factory/src/central-worktree/`](../central-worktree.md)

## Imports

- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/home.ts`](../base/home.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](../base/spawn.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/central-worktree/central.ts`](central.ts.md)
- [`packages/agent-factory/src/central-worktree/proof.ts`](proof.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)

## Imported by

- [`packages/agent-factory/src/central-worktree/central.ts`](central.ts.md)
- [`packages/agent-factory/src/central-worktree/land.ts`](land.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`targetMoved`](#interface-targetMoved) | function | ×11 | ×12 | Starts the detached run of `syncDependents` for `target` of the repository `cwd` lies in; a failure is only logged.… | `packages/agent-factory/src/central-worktree/sync.ts:511-523` |
| [`tipOf`](#interface-tipOf) | function | ×6 | ×12 | The commit `branch` of `repo` points at. | `packages/agent-factory/src/central-worktree/sync.ts:45-47` |
| [`SyncHooks`](#interface-SyncHooks) | interface | ×5 | ×4 | What a kind hands in for its central branches. | `packages/agent-factory/src/central-worktree/sync.ts:353-370` |
| [`SyncRecords`](#interface-SyncRecords) | interface | ×5 | ×7 | What only the records of waves and plans tell of commits; they lie in higher areas, so the caller hands it in. | `packages/agent-factory/src/central-worktree/sync.ts:528-534` |
| [`syncCentral`](#interface-syncCentral) | function | ×5 | ×6 | Merges the target and the tip of every source into the central branch. | `packages/agent-factory/src/central-worktree/sync.ts:80-82` |
| [`affectedFiles`](#interface-affectedFiles) | function | ×4 | ×4 | The changed files that matter to the touched ones, sorted: changed ∩ touched, plus each changed file a touched file… | `packages/agent-factory/src/central-worktree/sync.ts:550-557` |
| [`changedFiles`](#interface-changedFiles) | function | ×4 | ×4 | Files `from..to` changes, sorted. | `packages/agent-factory/src/central-worktree/sync.ts:537-539` |
| [`syncMessage`](#interface-syncMessage) | function | ×4 | ×3 | The message of an affected sync: `conflicts` first (resolving them comes before one's own work), the waves merged in… | `packages/agent-factory/src/central-worktree/sync.ts:575-587` |
| [`syncMoveError`](#interface-syncMoveError) | function | ×4 | ×3 |  | `packages/agent-factory/src/central-worktree/sync.ts:84-86` |
| [`ownChangeBase`](#interface-ownChangeBase) | function | ×3 | ×2 | A commit whose diff to the branch's tip is only what the branch itself changed: `taskBase`, with the commits of the… | `packages/agent-factory/src/central-worktree/sync.ts:230-237` |
| [`touchedFiles`](#interface-touchedFiles) | function | ×3 | ×2 | Files changed since `base` in `root`: committed plus uncommitted (tracked and untracked), sorted. | `packages/agent-factory/src/central-worktree/sync.ts:542-544` |
| [`commitConflicts`](#interface-commitConflicts) | function | ×2 | ×1 | The files in which the commits of the worktree's HEAD conflict with `commit`, sorted. | `packages/agent-factory/src/central-worktree/sync.ts:211-214` |
| [`markedFiles`](#interface-markedFiles) | function | ×2 | ×2 | The files of the worktree that hold conflict markers HEAD does not, sorted. | `packages/agent-factory/src/central-worktree/sync.ts:206-208` |
| [`ownChangeBaseSince`](#interface-ownChangeBaseSince) | function | ×2 | ×1 | A commit whose diff to the branch's tip is only what the branch itself changed after `since`, a commit of its history:… | `packages/agent-factory/src/central-worktree/sync.ts:247-255` |
| [`syncDependents`](#interface-syncDependents) | function | ×2 | ×1 | Syncs every open branch that has `start` as target or source, then those that build on these, each once and after… | `packages/agent-factory/src/central-worktree/sync.ts:387-400` |
| [`syncWorktree`](#interface-syncWorktree) | function | ×2 | ×1 | Merges `commit` into the worktree `root`; null when HEAD holds it already or a git operation is in progress. A merge,… | `packages/agent-factory/src/central-worktree/sync.ts:322-341` |
| [`SyncRun`](#interface-SyncRun) | interface | ×1 | ×0 |  | `packages/agent-factory/src/central-worktree/sync.ts:372-378` |
| [`SYNC_DIFF_LINES`](#interface-SYNC_DIFF_LINES) | constant | ×0 | ×0 | Lines of diff one sync message shows at most, over all its files. | `packages/agent-factory/src/central-worktree/sync.ts:40` |
| [`SyncMessageInput`](#interface-SyncMessageInput) | interface | ×0 | ×0 |  | `packages/agent-factory/src/central-worktree/sync.ts:559-567` |
| [`SyncProof`](#interface-SyncProof) | interface | ×0 | ×0 | What a look that starts at the target needs to tell whether its tip is green. | `packages/agent-factory/src/central-worktree/sync.ts:60-66` |
| [`WorktreeSync`](#interface-WorktreeSync) | interface | ×0 | ×0 |  | `packages/agent-factory/src/central-worktree/sync.ts:302-311` |

<a id="interface-targetMoved"></a>

**`targetMoved`** · `packages/agent-factory/src/central-worktree/sync.ts:511-523` · function · ×11 files · ×12 uses

```ts
export async function targetMoved(cwd: string, target: string, env: RunnerEnv = process.env, origin: string | null = null): Promise<void>
```

Starts the detached run of `syncDependents` for `target` of the repository `cwd` lies in; a failure is only logged.
Session `origin` is told of the end of a proof the run starts.

<a id="interface-tipOf"></a>

**`tipOf`** · `packages/agent-factory/src/central-worktree/sync.ts:45-47` · function · ×6 files · ×12 uses

```ts
export function tipOf(repo: string, branch: string): Promise<string>
```

The commit `branch` of `repo` points at.

<a id="interface-SyncHooks"></a>

**`SyncHooks`** · `packages/agent-factory/src/central-worktree/sync.ts:353-370` · interface · ×5 files · ×4 uses

```ts
export interface SyncHooks
```

What a kind hands in for its central branches.

<a id="interface-SyncRecords"></a>

**`SyncRecords`** · `packages/agent-factory/src/central-worktree/sync.ts:528-534` · interface · ×5 files · ×7 uses

```ts
export interface SyncRecords
```

What only the records of waves and plans tell of commits; they lie in higher areas, so the caller hands it in.

<a id="interface-syncCentral"></a>

**`syncCentral`** · `packages/agent-factory/src/central-worktree/sync.ts:80-82` · function · ×5 files · ×6 uses

```ts
export async function syncCentral(central: CentralBranch, targetCommit?: string | null, proof?: SyncProof): Promise<CentralSync>
```

Merges the target and the tip of every source into the central branch.
- With `proof` only a green commit of the target is merged, else `deferred: "unproven"`; without, the commit as it is
- The caller holds what keeps its agents from writing meanwhile

Parameters
----------
targetCommit : string | null | undefined
    string -> this commit of the target
    null -> nothing of the target, only the sources
    undefined -> the target's tip

<a id="interface-affectedFiles"></a>

**`affectedFiles`** · `packages/agent-factory/src/central-worktree/sync.ts:550-557` · function · ×4 files · ×4 uses

```ts
export async function affectedFiles(repo: string, commit: string | null, changed: readonly string[], touched: readonly string[]): Promise<string[]>
```

The changed files that matter to the touched ones, sorted: changed ∩ touched, plus each changed file a touched file
imports (repo-map's imports, read at `commit` of `repo`, null = its working tree). Empty = unaffected.

<a id="interface-changedFiles"></a>

**`changedFiles`** · `packages/agent-factory/src/central-worktree/sync.ts:537-539` · function · ×4 files · ×4 uses

```ts
export async function changedFiles(cwd: string, from: string, to: string): Promise<string[]>
```

Files `from..to` changes, sorted.

<a id="interface-syncMessage"></a>

**`syncMessage`** · `packages/agent-factory/src/central-worktree/sync.ts:575-587` · function · ×4 files · ×3 uses

```ts
export async function syncMessage({ cwd, from, to, files, conflicts, isDiffIncluded = true }: SyncMessageInput, { servedSpecifications }: Pick<SyncRecords, "servedSpecifications">): Promise<string>
```

The message of an affected sync: `conflicts` first (resolving them comes before one's own work), the waves merged
in `from..to` with the specifications they served, the subjects of the commits touching `files`, then each file's
diff, cut at `SYNC_DIFF_LINES` in total; a file cut or left out is named with the `git diff` that shows it.
Without `isDiffIncluded`, one `git diff` of all `files` stands in place of the diffs.

<a id="interface-syncMoveError"></a>

**`syncMoveError`** · `packages/agent-factory/src/central-worktree/sync.ts:84-86` · function · ×4 files · ×3 uses

```ts
export function syncMoveError({ branch, target }: CentralBranch, output: string): FactoryError
```

<a id="interface-ownChangeBase"></a>

**`ownChangeBase`** · `packages/agent-factory/src/central-worktree/sync.ts:230-237` · function · ×3 files · ×2 uses

```ts
export async function ownChangeBase({ repo, branch, target, sources, startedOn }: CentralBranch): Promise<string>
```

A commit whose diff to the branch's tip is only what the branch itself changed: `taskBase`, with the commits of the
target and the sources the branch holds merged in. With sources it starts on the target's own line
(`heldFirstParentCommit`): a source that also landed there is a second merge base, whose lines must not win.
- The target's lines where those conflict, so what the branch resolved between them counts as its own change
- Creates commits without a ref, moves nothing

<a id="interface-touchedFiles"></a>

**`touchedFiles`** · `packages/agent-factory/src/central-worktree/sync.ts:542-544` · function · ×3 files · ×2 uses

```ts
export async function touchedFiles(root: string, base: string): Promise<string[]>
```

Files changed since `base` in `root`: committed plus uncommitted (tracked and untracked), sorted.

<a id="interface-commitConflicts"></a>

**`commitConflicts`** · `packages/agent-factory/src/central-worktree/sync.ts:211-214` · function · ×2 files · ×1 uses

```ts
export async function commitConflicts(worktree: string, commit: string): Promise<string[]>
```

The files in which the commits of the worktree's HEAD conflict with `commit`, sorted.

<a id="interface-markedFiles"></a>

**`markedFiles`** · `packages/agent-factory/src/central-worktree/sync.ts:206-208` · function · ×2 files · ×2 uses

```ts
export async function markedFiles(worktree: string): Promise<string[]>
```

The files of the worktree that hold conflict markers HEAD does not, sorted.

<a id="interface-ownChangeBaseSince"></a>

**`ownChangeBaseSince`** · `packages/agent-factory/src/central-worktree/sync.ts:247-255` · function · ×2 files · ×1 uses

```ts
export async function ownChangeBaseSince(central: CentralBranch, since: string): Promise<string | null>
```

A commit whose diff to the branch's tip is only what the branch itself changed after `since`, a commit of its history:
`since` with the commits of the target and the sources the branch holds merged in.
- Conflict markers stay where those conflict with `since`, so every resolution of the branch is in the diff
- Null when such a conflict leaves a file without markers (one side deleted it, or it is binary): no base shows how the
  branch resolved it
- Creates commits without a ref, moves nothing

<a id="interface-syncDependents"></a>

**`syncDependents`** · `packages/agent-factory/src/central-worktree/sync.ts:387-400` · function · ×2 files · ×1 uses

```ts
export async function syncDependents(repo: string, start: string, env: RunnerEnv, run: SyncRun): Promise<void>
```

Syncs every open branch that has `start` as target or source, then those that build on these, each once and after
everything it builds on.
- One run per start branch at a time, and at most one that waits for it: a call that finds one waiting returns at once,
  since that one reads all tips after this move
- A branch that fails is logged and holds back no other; a failure before any is reached is thrown

<a id="interface-syncWorktree"></a>

**`syncWorktree`** · `packages/agent-factory/src/central-worktree/sync.ts:322-341` · function · ×2 files · ×1 uses

```ts
export async function syncWorktree(exec: Exec, root: string, { branch, mainBranch }: Pick<Task, "branch" | "mainBranch">, commit: string): Promise<WorktreeSync | null>
```

Merges `commit` into the worktree `root`; null when HEAD holds it already or a git operation is in
progress. A merge, never a rebase: the branch's base becomes the synced commit, so its squash stays its own work.
- HEAD becomes a merge commit built without the worktree. A commit never holds markers: when HEAD itself conflicts
  with `commit`, nothing is synced and the conflict is answered
- The working tree gets `commit` merged into its snapshot (tracked and untracked files; ignored ones untouched):
  uncommitted work is kept, a file both sides changed holds conflict markers. The index is HEAD's afterwards
- All or nothing: a failing step puts back the snapshot and the HEAD before

<a id="interface-SyncRun"></a>

**`SyncRun`** · `packages/agent-factory/src/central-worktree/sync.ts:372-378` · interface · ×1 files · ×0 uses

```ts
export interface SyncRun
```

<a id="interface-SYNC_DIFF_LINES"></a>

**`SYNC_DIFF_LINES`** · `packages/agent-factory/src/central-worktree/sync.ts:40` · constant · ×0 files · ×0 uses

```ts
export const SYNC_DIFF_LINES
```

Lines of diff one sync message shows at most, over all its files.

<a id="interface-SyncMessageInput"></a>

**`SyncMessageInput`** · `packages/agent-factory/src/central-worktree/sync.ts:559-567` · interface · ×0 files · ×0 uses

```ts
export interface SyncMessageInput
```

<a id="interface-SyncProof"></a>

**`SyncProof`** · `packages/agent-factory/src/central-worktree/sync.ts:60-66` · interface · ×0 files · ×0 uses

```ts
export interface SyncProof
```

What a look that starts at the target needs to tell whether its tip is green.

<a id="interface-WorktreeSync"></a>

**`WorktreeSync`** · `packages/agent-factory/src/central-worktree/sync.ts:302-311` · interface · ×0 files · ×0 uses

```ts
export interface WorktreeSync
```
