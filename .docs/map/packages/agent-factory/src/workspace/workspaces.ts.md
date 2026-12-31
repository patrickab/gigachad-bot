# `packages/agent-factory/src/workspace/workspaces.ts`

Stores, opens, renames and releases workspaces: long-lived worktrees for agents outside the factory.

A workspace gives an outside agent its own branch and prepared folder, forked from the branch it will later land on. This file owns the record of each one, which the sync, review, landing and full-run steps read and update, and the rule which action a state accepts. The factory ends a workspace only by a landing or an explicit release, never on its own by age, because it may hold the only copy of its work; the app's backend asks for the release of one that rests unused.

Consumes:
- The pool of prepared folders: a workspace's folder is a pool slot pinned to it, within the machine's cap
- The registered repositories; a workspace opens only in one of them, on a target branch that holds a `factory.yaml`
- The turn locks that `workspace-turns.ts` writes

Provides:
- Locked read and write of a workspace record, and lookup by id or unique prefix
- The one check of which action a workspace's state accepts, thrown by sync, land, review, rename, release and the storing of message and changelog entry
- The published view of a workspace, with its branch position, summed cost, full-run state and the actions its state accepts
- The branches a workspace can fork from and land on, or why the repository gives no worktree
- Opening a workspace that goes on with a released or landed one of the same repository
- Storage of the commit message, the changelog entry and the thread to ask, for the coming landing
- Whether any session, or any other than a given one, is in a turn, and the refusal as `busy` while one is

Invariants:
- A record is written only under its lock; steps that must not meet a starting landing or review hold the lock throughout
- Every release, also the one after a landing, first commits all open work but git-ignored files and untracked nested repositories onto the branch, then frees the slot
- A release deletes the branch only when the target holds every commit of it
- The commit message and changelog entry cannot change while the workspace lands or after it ended
- A failed open unpins the slot and deletes the new branch, but keeps an earlier workspace's branch it went on with
- No release while a session holds a turn lock of the workspace: it fails as `busy` and changes nothing; an agent that announces no turns is not seen
- Whether a turn runs must be read under the record's lock

State:
- One JSON file per workspace under `workspaces/` in the factory home, with its locks beside it; released and landed ones stay on disk

Facts:
- The backend remembers the answer of the targets listing by the git state it reads (`list_targets` in `factory_workspaces.py`): a new input to the listing must be added there too
- The view's `actions` tells the state only: a landing or release it lists can still fail as `busy` while an agent's turn runs
- The view's `lastActiveAt` is the creation time and `releasesAt` null, both kept only so that the answer's shape does not break; a record of an older release can still hold a `lastActiveAt` of its own, which the view overrides
- A landed record's `lastLand.detail` names what failed after the landing and a branch that holds commits its target lacks, such as edits made during the landing; it is written together with `landed`, so a waiting reader sees both
- When committing the open work fails after a landing, the record still reads `landed` and the folder stays pinned to it
- The listing leaves out landed and released workspaces, while a lookup by id still finds them
- A release frees the slot before it clears the record's path: one cut short in between leaves a path another workspace can then hold; the repeated release commits open work only from a slot still pinned to the workspace, so it touches nothing in it
- A full run recorded as `running` whose lock is free is shown as `error`; the record is read again after the lock check, as the runner writes the end before it gives up the lock
- Only a landing on the default branch is published (push and after-land hook); any other target stays local
- Open work is committed from a tree snapshot without touching index or files, so the commit holds it even in the middle of a rebase
- A new branch name is checked as a full ref, because git's branch check would expand `@{-N}` to another branch
- Records of older releases lack some optional fields, so absence has a meaning of its own

## Directory

- [`packages/agent-factory/src/workspace/`](../workspace.md)

## Imports

- [`packages/agent-factory/src/answer-schemas.ts`](../answer-schemas.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/config.ts`](../base/config.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/home.ts`](../base/home.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/central-worktree/central.ts`](../central-worktree/central.ts.md)
- [`packages/agent-factory/src/task/commitmsg.ts`](../task/commitmsg.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-tasks.ts`](../actions/actions-tasks.ts.md)
- [`packages/agent-factory/src/actions/actions-workspaces.ts`](../actions/actions-workspaces.ts.md)
- [`packages/agent-factory/src/central-worktree/central-test-kit.ts`](../central-worktree/central-test-kit.ts.md)
- [`packages/agent-factory/src/views/session-landings.ts`](../views/session-landings.ts.md)
- [`packages/agent-factory/src/views/tree-input.ts`](../views/tree-input.ts.md)
- [`packages/agent-factory/src/workspace/workspace-full-run.ts`](workspace-full-run.ts.md)
- [`packages/agent-factory/src/workspace/workspace-land.ts`](workspace-land.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review-runner.ts`](workspace-review-runner.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review.ts`](workspace-review.ts.md)
- [`packages/agent-factory/src/workspace/workspace-sync.ts`](workspace-sync.ts.md)
- [`packages/agent-factory/src/workspace/workspace-turns.ts`](workspace-turns.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WorkspaceRecord`](#interface-WorkspaceRecord) | interface | ×7 | ×40 |  | `packages/agent-factory/src/workspace/workspaces.ts:45-82` |
| [`findWorkspace`](#interface-findWorkspace) | function | ×6 | ×14 | By id or a unique prefix; `not_found` else. | `packages/agent-factory/src/workspace/workspaces.ts:171-173` |
| [`listWorkspaces`](#interface-listWorkspaces) | function | ×5 | ×5 | The workspaces that hold a worktree, oldest first; `repo` a primary checkout. | `packages/agent-factory/src/workspace/workspaces.ts:176-181` |
| [`updateWorkspace`](#interface-updateWorkspace) | function | ×5 | ×9 | `change` applied to the record `id` (exact) under its lock, and written. | `packages/agent-factory/src/workspace/workspaces.ts:206-208` |
| [`restingState`](#interface-restingState) | constant | ×4 | ×5 | The state of a workspace no job holds: `conflict` while markers remain, else `open`. | `packages/agent-factory/src/workspace/workspaces.ts:168` |
| [`workspaceCentral`](#interface-workspaceCentral) | constant | ×4 | ×7 | The workspace's central branch as the shared code of `central-worktree/` takes it. | `packages/agent-factory/src/workspace/workspaces.ts:102` |
| [`requireWorkspaceAction`](#interface-requireWorkspaceAction) | function | ×3 | ×5 | Throws the workspace's refusal of `action`. | `packages/agent-factory/src/workspace/workspaces.ts:162-165` |
| [`withWorkspace`](#interface-withWorkspace) | function | ×3 | ×5 | `act` on the record `id` (exact), read under its lock that is held until `act` ends; `save` writes a changed record. | `packages/agent-factory/src/workspace/workspaces.ts:194-203` |
| [`workspaceView`](#interface-workspaceView) | function | ×3 | ×9 | The published view: `base` and `behind` from git, `cost` the sum of `costs`, `repo` the primary checkout as… | `packages/agent-factory/src/workspace/workspaces.ts:211-217` |
| [`openWorkspace`](#interface-openWorkspace) | function | ×2 | ×2 | A new workspace in state `open`; `repo` a primary checkout registered with `repos.add`, `target` the branch it forks… | `packages/agent-factory/src/workspace/workspaces.ts:305-345` |
| [`requireTargetBranch`](#interface-requireTargetBranch) | function | ×2 | ×2 | Refuses a workspace whose target branch was deleted or rewritten since it opened: nothing to review against or land on. | `packages/agent-factory/src/workspace/workspaces.ts:283-287` |
| [`workspaceRefusal`](#interface-workspaceRefusal) | function | ×2 | ×2 | Why the workspace's state refuses `action`, null when it accepts it. A turn running in the worktree is… | `packages/agent-factory/src/workspace/workspaces.ts:134-159` |
| [`FullRun`](#interface-FullRun) | type | ×1 | ×4 |  | `packages/agent-factory/src/workspace/workspaces.ts:43` |
| [`fixTaskLockPath`](#interface-fixTaskLockPath) | constant | ×1 | ×1 | Held while a full run of `repo` looks for its unfinished fix task or starts one. | `packages/agent-factory/src/workspace/workspaces.ts:95` |
| [`fullRunLockPath`](#interface-fullRunLockPath) | constant | ×1 | ×1 | Held by the runner that follows the workspace's full run. | `packages/agent-factory/src/workspace/workspaces.ts:93` |
| [`isTurnRunning`](#interface-isTurnRunning) | function | ×1 | ×3 | Whether a session other than `session` (null: any) is in a turn; read under the record's lock. | `packages/agent-factory/src/workspace/workspaces.ts:120-126` |
| [`listFolderHolders`](#interface-listFolderHolders) | function | ×1 | ×1 | The workspaces whose folder is not freed: the listed ones and a landed one until its release. | `packages/agent-factory/src/workspace/workspaces.ts:189-191` |
| [`listLandedBy`](#interface-listLandedBy) | function | ×1 | ×1 | The landed workspaces whose work the engine thread `thread` did, in no order. | `packages/agent-factory/src/workspace/workspaces.ts:184-186` |
| [`readRecord`](#interface-readRecord) | function | ×1 | ×1 | The record `id` (exact) as it is now. | `packages/agent-factory/src/workspace/workspaces.ts:105-107` |
| [`releaseLanded`](#interface-releaseLanded) | function | ×1 | ×1 | Records the landing of `commit` and releases the workspace in one write: whoever reads `landed` also reads what its… | `packages/agent-factory/src/workspace/workspaces.ts:387-399` |
| [`releaseWorkspace`](#interface-releaseWorkspace) | function | ×1 | ×1 | Frees the workspace's slot; its open work committed onto its branch first. The branch stays while it holds commits its… | `packages/agent-factory/src/workspace/workspaces.ts:378-384` |
| [`renameCentralBranch`](#interface-renameCentralBranch) | function | ×1 | ×1 | Renames the workspace's central branch (`git branch -m`: its worktree follows). Refused while it lands or is reviewed… | `packages/agent-factory/src/workspace/workspaces.ts:423-435` |
| [`requireNoTurn`](#interface-requireNoTurn) | function | ×1 | ×1 | Refuses as `busy` while any session, the caller's own included, is in a turn; called under the record's lock. | `packages/agent-factory/src/workspace/workspaces.ts:129-131` |
| [`requireSharedHistory`](#interface-requireSharedHistory) | function | ×1 | ×3 | Refuses a workspace whose branch shares no commit with its existing target: the target's history was rewritten. | `packages/agent-factory/src/workspace/workspaces.ts:290-295` |
| [`storeChangelog`](#interface-storeChangelog) | function | ×1 | ×1 | Stores who words the workspace's landing: the changelog entry `text`, `thread` to ask for what is not written yet. Each… | `packages/agent-factory/src/workspace/workspaces.ts:451-460` |
| [`storeCommitMessage`](#interface-storeCommitMessage) | function | ×1 | ×1 | Stores the message the workspace's landing commits, replacing an earlier one. Refused while it lands and once it ended. | `packages/agent-factory/src/workspace/workspaces.ts:438-445` |
| [`turnLockPath`](#interface-turnLockPath) | constant | ×1 | ×2 |  | `packages/agent-factory/src/workspace/workspaces.ts:98` |
| [`turnsDir`](#interface-turnsDir) | constant | ×1 | ×1 | Holds one lock per session whose turn runs in the workspace. | `packages/agent-factory/src/workspace/workspaces.ts:97` |
| [`workspaceTargets`](#interface-workspaceTargets) | function | ×1 | ×1 | The local branches of `repo` that hold a `factory.yaml`, the last committed first, without those a pi-slot has checked… | `packages/agent-factory/src/workspace/workspaces.ts:254-266` |
| [`workspacesDir`](#interface-workspacesDir) | constant | ×1 | ×1 |  | `packages/agent-factory/src/workspace/workspaces.ts:89` |
| [`WorkspaceTargets`](#interface-WorkspaceTargets) | type | ×0 | ×0 |  | `packages/agent-factory/src/workspace/workspaces.ts:244` |

<a id="interface-WorkspaceRecord"></a>

**`WorkspaceRecord`** · `packages/agent-factory/src/workspace/workspaces.ts:45-82` · interface · ×7 files · ×40 uses

```ts
export interface WorkspaceRecord
```

<a id="interface-findWorkspace"></a>

**`findWorkspace`** · `packages/agent-factory/src/workspace/workspaces.ts:171-173` · function · ×6 files · ×14 uses

```ts
export async function findWorkspace(id: string): Promise<WorkspaceRecord>
```

By id or a unique prefix; `not_found` else.

<a id="interface-listWorkspaces"></a>

**`listWorkspaces`** · `packages/agent-factory/src/workspace/workspaces.ts:176-181` · function · ×5 files · ×5 uses

```ts
export async function listWorkspaces(filter: { repo?: string; owner?: string } = {}): Promise<WorkspaceRecord[]>
```

The workspaces that hold a worktree, oldest first; `repo` a primary checkout.

<a id="interface-updateWorkspace"></a>

**`updateWorkspace`** · `packages/agent-factory/src/workspace/workspaces.ts:206-208` · function · ×5 files · ×9 uses

```ts
export function updateWorkspace(id: string, change: (record: WorkspaceRecord) => WorkspaceRecord): Promise<WorkspaceRecord>
```

`change` applied to the record `id` (exact) under its lock, and written.

<a id="interface-restingState"></a>

**`restingState`** · `packages/agent-factory/src/workspace/workspaces.ts:168` · constant · ×4 files · ×5 uses

```ts
export const restingState
```

The state of a workspace no job holds: `conflict` while markers remain, else `open`.

<a id="interface-workspaceCentral"></a>

**`workspaceCentral`** · `packages/agent-factory/src/workspace/workspaces.ts:102` · constant · ×4 files · ×7 uses

```ts
export const workspaceCentral
```

The workspace's central branch as the shared code of `central-worktree/` takes it.

<a id="interface-requireWorkspaceAction"></a>

**`requireWorkspaceAction`** · `packages/agent-factory/src/workspace/workspaces.ts:162-165` · function · ×3 files · ×5 uses

```ts
export function requireWorkspaceAction(record: WorkspaceRecord, action: WorkspaceActionName): void
```

Throws the workspace's refusal of `action`.

<a id="interface-withWorkspace"></a>

**`withWorkspace`** · `packages/agent-factory/src/workspace/workspaces.ts:194-203` · function · ×3 files · ×5 uses

```ts
export async function withWorkspace<T>(
  id: string,
  act: (record: WorkspaceRecord, save: (changed: WorkspaceRecord) => Promise<WorkspaceRecord>) => Promise<T>,
): Promise<T>
```

`act` on the record `id` (exact), read under its lock that is held until `act` ends; `save` writes a changed record.

<a id="interface-workspaceView"></a>

**`workspaceView`** · `packages/agent-factory/src/workspace/workspaces.ts:211-217` · function · ×3 files · ×9 uses

```ts
export async function workspaceView(record: WorkspaceRecord): Promise<WorkspaceView>
```

The published view: `base` and `behind` from git, `cost` the sum of `costs`, `repo` the primary checkout as `repos.list` names it.

<a id="interface-openWorkspace"></a>

**`openWorkspace`** · `packages/agent-factory/src/workspace/workspaces.ts:305-345` · function · ×2 files · ×2 uses

```ts
export async function openWorkspace(input: { repo: string; title: string; owner?: string; target?: string; from?: string }): Promise<WorkspaceRecord>
```

A new workspace in state `open`; `repo` a primary checkout registered with `repos.add`, `target` the branch it forks from and lands on.
`from`, an ended workspace, is gone on with: a released one on its branch (`continuedBranch`), a landed one afresh from `target`.

<a id="interface-requireTargetBranch"></a>

**`requireTargetBranch`** · `packages/agent-factory/src/workspace/workspaces.ts:283-287` · function · ×2 files · ×2 uses

```ts
export async function requireTargetBranch(record: WorkspaceRecord): Promise<void>
```

Refuses a workspace whose target branch was deleted or rewritten since it opened: nothing to review against or land on.

<a id="interface-workspaceRefusal"></a>

**`workspaceRefusal`** · `packages/agent-factory/src/workspace/workspaces.ts:134-159` · function · ×2 files · ×2 uses

```ts
export function workspaceRefusal({ id, state, path }: WorkspaceRecord, action: WorkspaceActionName): FactoryError | null
```

Why the workspace's state refuses `action`, null when it accepts it. A turn running in the worktree is `requireNoTurn`'s.

<a id="interface-FullRun"></a>

**`FullRun`** · `packages/agent-factory/src/workspace/workspaces.ts:43` · type · ×1 files · ×4 uses

```ts
export type FullRun
```

<a id="interface-fixTaskLockPath"></a>

**`fixTaskLockPath`** · `packages/agent-factory/src/workspace/workspaces.ts:95` · constant · ×1 files · ×1 uses

```ts
export const fixTaskLockPath
```

Held while a full run of `repo` looks for its unfinished fix task or starts one.

<a id="interface-fullRunLockPath"></a>

**`fullRunLockPath`** · `packages/agent-factory/src/workspace/workspaces.ts:93` · constant · ×1 files · ×1 uses

```ts
export const fullRunLockPath
```

Held by the runner that follows the workspace's full run.

<a id="interface-isTurnRunning"></a>

**`isTurnRunning`** · `packages/agent-factory/src/workspace/workspaces.ts:120-126` · function · ×1 files · ×3 uses

```ts
export async function isTurnRunning(id: string, session: string | null): Promise<boolean>
```

Whether a session other than `session` (null: any) is in a turn; read under the record's lock.

<a id="interface-listFolderHolders"></a>

**`listFolderHolders`** · `packages/agent-factory/src/workspace/workspaces.ts:189-191` · function · ×1 files · ×1 uses

```ts
export async function listFolderHolders(): Promise<WorkspaceRecord[]>
```

The workspaces whose folder is not freed: the listed ones and a landed one until its release.

<a id="interface-listLandedBy"></a>

**`listLandedBy`** · `packages/agent-factory/src/workspace/workspaces.ts:184-186` · function · ×1 files · ×1 uses

```ts
export async function listLandedBy(thread: string): Promise<WorkspaceRecord[]>
```

The landed workspaces whose work the engine thread `thread` did, in no order.

<a id="interface-readRecord"></a>

**`readRecord`** · `packages/agent-factory/src/workspace/workspaces.ts:105-107` · function · ×1 files · ×1 uses

```ts
export async function readRecord(id: string): Promise<WorkspaceRecord>
```

The record `id` (exact) as it is now.

<a id="interface-releaseLanded"></a>

**`releaseLanded`** · `packages/agent-factory/src/workspace/workspaces.ts:387-399` · function · ×1 files · ×1 uses

```ts
export async function releaseLanded(id: string, commit: string, followUpFailure: string | null = null): Promise<WorkspaceRecord>
```

Records the landing of `commit` and releases the workspace in one write: whoever reads `landed` also reads what its branch still holds.

<a id="interface-releaseWorkspace"></a>

**`releaseWorkspace`** · `packages/agent-factory/src/workspace/workspaces.ts:378-384` · function · ×1 files · ×1 uses

```ts
export async function releaseWorkspace(id: string): Promise<WorkspaceRecord>
```

Frees the workspace's slot; its open work committed onto its branch first. The branch stays while it holds commits its
target lacks. Idempotent; refused while it lands, `busy` while an agent's turn runs in it.
Under the record's lock: no land and no turn starts meanwhile.

<a id="interface-renameCentralBranch"></a>

**`renameCentralBranch`** · `packages/agent-factory/src/workspace/workspaces.ts:423-435` · function · ×1 files · ×1 uses

```ts
export async function renameCentralBranch(id: string, branch: string): Promise<WorkspaceRecord>
```

Renames the workspace's central branch (`git branch -m`: its worktree follows). Refused while it lands or is reviewed (both
jobs read the branch), once it ended, for a name git refuses and for a branch that exists. Under the record's lock.

<a id="interface-requireNoTurn"></a>

**`requireNoTurn`** · `packages/agent-factory/src/workspace/workspaces.ts:129-131` · function · ×1 files · ×1 uses

```ts
export async function requireNoTurn(id: string): Promise<void>
```

Refuses as `busy` while any session, the caller's own included, is in a turn; called under the record's lock.

<a id="interface-requireSharedHistory"></a>

**`requireSharedHistory`** · `packages/agent-factory/src/workspace/workspaces.ts:290-295` · function · ×1 files · ×3 uses

```ts
export async function requireSharedHistory({ id, repo, path, branch, target }: WorkspaceRecord): Promise<void>
```

Refuses a workspace whose branch shares no commit with its existing target: the target's history was rewritten.

<a id="interface-storeChangelog"></a>

**`storeChangelog`** · `packages/agent-factory/src/workspace/workspaces.ts:451-460` · function · ×1 files · ×1 uses

```ts
export async function storeChangelog(id: string, { text, thread }: { text?: string; thread?: string }): Promise<WorkspaceRecord>
```

Stores who words the workspace's landing: the changelog entry `text`, `thread` to ask for what is not written yet. Each
replaces an earlier one. Refused while it lands and once it ended.

<a id="interface-storeCommitMessage"></a>

**`storeCommitMessage`** · `packages/agent-factory/src/workspace/workspaces.ts:438-445` · function · ×1 files · ×1 uses

```ts
export async function storeCommitMessage(id: string, message: string): Promise<WorkspaceRecord>
```

Stores the message the workspace's landing commits, replacing an earlier one. Refused while it lands and once it ended.

<a id="interface-turnLockPath"></a>

**`turnLockPath`** · `packages/agent-factory/src/workspace/workspaces.ts:98` · constant · ×1 files · ×2 uses

```ts
export const turnLockPath
```

<a id="interface-turnsDir"></a>

**`turnsDir`** · `packages/agent-factory/src/workspace/workspaces.ts:97` · constant · ×1 files · ×1 uses

```ts
export const turnsDir
```

Holds one lock per session whose turn runs in the workspace.

<a id="interface-workspaceTargets"></a>

**`workspaceTargets`** · `packages/agent-factory/src/workspace/workspaces.ts:254-266` · function · ×1 files · ×1 uses

```ts
export async function workspaceTargets(repo: string): Promise<WorkspaceTargets>
```

The local branches of `repo` that hold a `factory.yaml`, the last committed first, without those a pi-slot has checked
out: they belong to a running task or workspace. `current` is the primary checkout's branch, else the default branch.
The backend remembers this answer by what is read here (`list_targets` in factory_workspaces.py): change both.

<a id="interface-workspacesDir"></a>

**`workspacesDir`** · `packages/agent-factory/src/workspace/workspaces.ts:89` · constant · ×1 files · ×1 uses

```ts
export const workspacesDir
```

<a id="interface-WorkspaceTargets"></a>

**`WorkspaceTargets`** · `packages/agent-factory/src/workspace/workspaces.ts:244` · type · ×0 files · ×0 uses

```ts
export type WorkspaceTargets
```
