# `packages/agent-factory/src/central-worktree/sync.ts`

Brings the factory's long-lived branches up to date with the branches they build on, without a model.

A long-lived branch builds on its target, the branch it will land on, and may list sources, further branches whose code it needs. When a branch moves or turns green, a detached run merges it into the branches that have it as target or source, then goes on to what builds on those. Affected agents are told which incoming commits matter to their work. It also works out which part of a branch's content is the branch's own change.

Consumes:
- The gate proof of a tip and the guarded branch move of merge-queue
- Per kind of central branch, hooks that know its open branches, record lock and whom to tell

Provides:
- One call that says a branch moved and starts the detached sync run; its failure is only logged
- Merges of the target and every source into a central branch, each tried on its own, with conflicts answered as commit and files rather than thrown; a checkout gets the target only
- A commit whose diff to a central branch's tip is only the branch's own change, creating no ref and moving nothing

Invariants:
- In a run each branch is synced once, after every branch of the run it builds on; one in a loop, or building on one, is logged and skipped
- A waiting run gives up its waiting lock before it reads the first tip: a move announced later must start a further run

Facts:
- Of a target the run starts at, or that is no open central branch, only a green tip merges; the tips of other targets and of all sources merge as they are, also while the target has no green tip
- Every call that says a branch moved starts a new Bun process, which ends at once when another one already waits to run for the same branch; the session that one would have told of a proof's end is dropped with it
- Refused commits are tried again after others merged: a source may bring the target's commit in resolved, and the answered files are those against the branch's new tip
- The own-change base takes the target's side where target and source conflict, in lines and in files one of them deleted, so a resolution that keeps the target's side does not show in the diff
- With sources the own-change base starts from the newest commit on the target's first-parent history the branch holds, not from any merge base: a source that also landed on the target is a second merge base, whose lines would win
- The same conflict is answered by every sync until it is resolved: nothing here remembers it, the kind's hook has to
- A refused move counts as overtaken when the branch moved meanwhile: two syncs of the same tips in the same second make the same commit, and the slower one is read again instead of failing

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
| [`targetMoved`](#interface-targetMoved) | function | ×11 | ×12 | Starts the detached run of `syncDependents` for `target` of the repository `cwd` lies in; a failure is only logged.… | `packages/agent-factory/src/central-worktree/sync.ts:470-482` |
| [`tipOf`](#interface-tipOf) | function | ×6 | ×12 | The commit `branch` of `repo` points at. | `packages/agent-factory/src/central-worktree/sync.ts:44-46` |
| [`SyncHooks`](#interface-SyncHooks) | interface | ×5 | ×4 | What a kind hands in for its central branches. | `packages/agent-factory/src/central-worktree/sync.ts:312-329` |
| [`SyncRecords`](#interface-SyncRecords) | interface | ×5 | ×7 | What only the records of waves and plans tell of commits; they lie in higher areas, so the caller hands it in. | `packages/agent-factory/src/central-worktree/sync.ts:487-493` |
| [`syncCentral`](#interface-syncCentral) | function | ×5 | ×6 | Merges the target and the tip of every source into the central branch. | `packages/agent-factory/src/central-worktree/sync.ts:79-81` |
| [`affectedFiles`](#interface-affectedFiles) | function | ×4 | ×4 | The changed files that matter to the touched ones, sorted: changed ∩ touched, plus each changed file a touched file… | `packages/agent-factory/src/central-worktree/sync.ts:509-516` |
| [`changedFiles`](#interface-changedFiles) | function | ×4 | ×4 | Files `from..to` changes, sorted. | `packages/agent-factory/src/central-worktree/sync.ts:496-498` |
| [`syncMessage`](#interface-syncMessage) | function | ×4 | ×3 | The message of an affected sync: `conflicts` first (resolving them comes before one's own work), the waves merged in… | `packages/agent-factory/src/central-worktree/sync.ts:531-543` |
| [`syncMoveError`](#interface-syncMoveError) | function | ×4 | ×3 |  | `packages/agent-factory/src/central-worktree/sync.ts:83-85` |
| [`touchedFiles`](#interface-touchedFiles) | function | ×3 | ×2 | Files changed since `base` in `root`: committed plus uncommitted (tracked and untracked), sorted. | `packages/agent-factory/src/central-worktree/sync.ts:501-503` |
| [`commitConflicts`](#interface-commitConflicts) | function | ×2 | ×1 | The files in which the commits of the worktree's HEAD conflict with `commit`, sorted. | `packages/agent-factory/src/central-worktree/sync.ts:210-213` |
| [`markedFiles`](#interface-markedFiles) | function | ×2 | ×2 | The files of the worktree that hold conflict markers HEAD does not, sorted. | `packages/agent-factory/src/central-worktree/sync.ts:205-207` |
| [`ownChangeBase`](#interface-ownChangeBase) | function | ×2 | ×1 | A commit whose diff to the branch's tip is only what the branch itself changed: `taskBase`, with the commits of the… | `packages/agent-factory/src/central-worktree/sync.ts:229-240` |
| [`syncDependents`](#interface-syncDependents) | function | ×2 | ×1 | Syncs every open branch that has `start` as target or source, then those that build on these, each once and after… | `packages/agent-factory/src/central-worktree/sync.ts:346-359` |
| [`syncWorktree`](#interface-syncWorktree) | function | ×2 | ×1 | Merges `commit` into the worktree `root`; null when HEAD holds it already or a git operation is in progress. A merge,… | `packages/agent-factory/src/central-worktree/sync.ts:281-300` |
| [`SyncRun`](#interface-SyncRun) | interface | ×1 | ×0 |  | `packages/agent-factory/src/central-worktree/sync.ts:331-337` |
| [`SYNC_DIFF_LINES`](#interface-SYNC_DIFF_LINES) | constant | ×0 | ×0 | Lines of diff one sync message shows at most, over all its files. | `packages/agent-factory/src/central-worktree/sync.ts:39` |
| [`SyncMessageInput`](#interface-SyncMessageInput) | interface | ×0 | ×0 |  | `packages/agent-factory/src/central-worktree/sync.ts:518-524` |
| [`SyncProof`](#interface-SyncProof) | interface | ×0 | ×0 | What a look that starts at the target needs to tell whether its tip is green. | `packages/agent-factory/src/central-worktree/sync.ts:59-65` |
| [`WorktreeSync`](#interface-WorktreeSync) | interface | ×0 | ×0 |  | `packages/agent-factory/src/central-worktree/sync.ts:261-270` |

<a id="interface-targetMoved"></a>

**`targetMoved`** · `packages/agent-factory/src/central-worktree/sync.ts:470-482` · function · ×11 files · ×12 uses

```ts
export async function targetMoved(cwd: string, target: string, env: RunnerEnv = process.env, origin: string | null = null): Promise<void>
```

Starts the detached run of `syncDependents` for `target` of the repository `cwd` lies in; a failure is only logged.
Session `origin` is told of the end of a proof the run starts.

<a id="interface-tipOf"></a>

**`tipOf`** · `packages/agent-factory/src/central-worktree/sync.ts:44-46` · function · ×6 files · ×12 uses

```ts
export function tipOf(repo: string, branch: string): Promise<string>
```

The commit `branch` of `repo` points at.

<a id="interface-SyncHooks"></a>

**`SyncHooks`** · `packages/agent-factory/src/central-worktree/sync.ts:312-329` · interface · ×5 files · ×4 uses

```ts
export interface SyncHooks
```

What a kind hands in for its central branches.

<a id="interface-SyncRecords"></a>

**`SyncRecords`** · `packages/agent-factory/src/central-worktree/sync.ts:487-493` · interface · ×5 files · ×7 uses

```ts
export interface SyncRecords
```

What only the records of waves and plans tell of commits; they lie in higher areas, so the caller hands it in.

<a id="interface-syncCentral"></a>

**`syncCentral`** · `packages/agent-factory/src/central-worktree/sync.ts:79-81` · function · ×5 files · ×6 uses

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

**`affectedFiles`** · `packages/agent-factory/src/central-worktree/sync.ts:509-516` · function · ×4 files · ×4 uses

```ts
export async function affectedFiles(repo: string, commit: string | null, changed: readonly string[], touched: readonly string[]): Promise<string[]>
```

The changed files that matter to the touched ones, sorted: changed ∩ touched, plus each changed file a touched file
imports (repo-map's imports, read at `commit` of `repo`, null = its working tree). Empty = unaffected.

<a id="interface-changedFiles"></a>

**`changedFiles`** · `packages/agent-factory/src/central-worktree/sync.ts:496-498` · function · ×4 files · ×4 uses

```ts
export async function changedFiles(cwd: string, from: string, to: string): Promise<string[]>
```

Files `from..to` changes, sorted.

<a id="interface-syncMessage"></a>

**`syncMessage`** · `packages/agent-factory/src/central-worktree/sync.ts:531-543` · function · ×4 files · ×3 uses

```ts
export async function syncMessage({ cwd, from, to, files, conflicts }: SyncMessageInput, { servedSpecifications }: Pick<SyncRecords, "servedSpecifications">): Promise<string>
```

The message of an affected sync: `conflicts` first (resolving them comes before one's own work), the waves merged
in `from..to` with the specifications they served, the subjects of the commits touching `files`, then each file's
diff, cut at `SYNC_DIFF_LINES` in total; a file cut or left out is named with the `git diff` that shows it.

<a id="interface-syncMoveError"></a>

**`syncMoveError`** · `packages/agent-factory/src/central-worktree/sync.ts:83-85` · function · ×4 files · ×3 uses

```ts
export function syncMoveError({ branch, target }: CentralBranch, output: string): FactoryError
```

<a id="interface-touchedFiles"></a>

**`touchedFiles`** · `packages/agent-factory/src/central-worktree/sync.ts:501-503` · function · ×3 files · ×2 uses

```ts
export async function touchedFiles(root: string, base: string): Promise<string[]>
```

Files changed since `base` in `root`: committed plus uncommitted (tracked and untracked), sorted.

<a id="interface-commitConflicts"></a>

**`commitConflicts`** · `packages/agent-factory/src/central-worktree/sync.ts:210-213` · function · ×2 files · ×1 uses

```ts
export async function commitConflicts(worktree: string, commit: string): Promise<string[]>
```

The files in which the commits of the worktree's HEAD conflict with `commit`, sorted.

<a id="interface-markedFiles"></a>

**`markedFiles`** · `packages/agent-factory/src/central-worktree/sync.ts:205-207` · function · ×2 files · ×2 uses

```ts
export async function markedFiles(worktree: string): Promise<string[]>
```

The files of the worktree that hold conflict markers HEAD does not, sorted.

<a id="interface-ownChangeBase"></a>

**`ownChangeBase`** · `packages/agent-factory/src/central-worktree/sync.ts:229-240` · function · ×2 files · ×1 uses

```ts
export async function ownChangeBase({ repo, branch, target, sources, startedOn }: CentralBranch): Promise<string>
```

A commit whose diff to the branch's tip is only what the branch itself changed: `taskBase`, with the commits of the
target and the sources the branch holds merged in. With sources it starts on the target's own line
(`heldFirstParentCommit`): a source that also landed there is a second merge base, whose lines must not win.
- The target's lines where those conflict, so what the branch resolved between them counts as its own change
- Creates commits without a ref, moves nothing

<a id="interface-syncDependents"></a>

**`syncDependents`** · `packages/agent-factory/src/central-worktree/sync.ts:346-359` · function · ×2 files · ×1 uses

```ts
export async function syncDependents(repo: string, start: string, env: RunnerEnv, run: SyncRun): Promise<void>
```

Syncs every open branch that has `start` as target or source, then those that build on these, each once and after
everything it builds on.
- One run per start branch at a time, and at most one that waits for it: a call that finds one waiting returns at once,
  since that one reads all tips after this move
- A branch that fails is logged and holds back no other; a failure before any is reached is thrown

<a id="interface-syncWorktree"></a>

**`syncWorktree`** · `packages/agent-factory/src/central-worktree/sync.ts:281-300` · function · ×2 files · ×1 uses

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

**`SyncRun`** · `packages/agent-factory/src/central-worktree/sync.ts:331-337` · interface · ×1 files · ×0 uses

```ts
export interface SyncRun
```

<a id="interface-SYNC_DIFF_LINES"></a>

**`SYNC_DIFF_LINES`** · `packages/agent-factory/src/central-worktree/sync.ts:39` · constant · ×0 files · ×0 uses

```ts
export const SYNC_DIFF_LINES
```

Lines of diff one sync message shows at most, over all its files.

<a id="interface-SyncMessageInput"></a>

**`SyncMessageInput`** · `packages/agent-factory/src/central-worktree/sync.ts:518-524` · interface · ×0 files · ×0 uses

```ts
export interface SyncMessageInput
```

<a id="interface-SyncProof"></a>

**`SyncProof`** · `packages/agent-factory/src/central-worktree/sync.ts:59-65` · interface · ×0 files · ×0 uses

```ts
export interface SyncProof
```

What a look that starts at the target needs to tell whether its tip is green.

<a id="interface-WorktreeSync"></a>

**`WorktreeSync`** · `packages/agent-factory/src/central-worktree/sync.ts:261-270` · interface · ×0 files · ×0 uses

```ts
export interface WorktreeSync
```
