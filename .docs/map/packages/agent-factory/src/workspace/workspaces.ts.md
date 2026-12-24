# `packages/agent-factory/src/workspace/workspaces.ts`

Workspaces (contract `workspaces`): the record of an outside agent's long-lived worktree, its store and its open and…

## Directory

- [`packages/agent-factory/src/workspace/`](../workspace.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pool/pi-slots.ts`](../pool/pi-slots.ts.md)
- [`packages/agent-factory/src/task/commitmsg.ts`](../task/commitmsg.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/merge.ts`](../task/merge.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-tasks.ts`](../actions/actions-tasks.ts.md)
- [`packages/agent-factory/src/actions/actions-workspaces.ts`](../actions/actions-workspaces.ts.md)
- [`packages/agent-factory/src/views/tree-input.ts`](../views/tree-input.ts.md)
- [`packages/agent-factory/src/workspace/sync-dependents.ts`](sync-dependents.ts.md)
- [`packages/agent-factory/src/workspace/workspace-full-run.ts`](workspace-full-run.ts.md)
- [`packages/agent-factory/src/workspace/workspace-land.ts`](workspace-land.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review-runner.ts`](workspace-review-runner.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review.ts`](workspace-review.ts.md)
- [`packages/agent-factory/src/workspace/workspace-sync.ts`](workspace-sync.ts.md)
- [`packages/agent-factory/src/workspace/workspace-turns.ts`](workspace-turns.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WorkspaceRecord`](#interface-WorkspaceRecord) | interface | ×7 | ×38 |  | `packages/agent-factory/src/workspace/workspaces.ts:34-60` |
| [`findWorkspace`](#interface-findWorkspace) | function | ×7 | ×17 | By id or a unique prefix; `not_found` else. | `packages/agent-factory/src/workspace/workspaces.ts:95-97` |
| [`listWorkspaces`](#interface-listWorkspaces) | function | ×6 | ×6 | The workspaces that hold a worktree, oldest first; `repo` a primary checkout. | `packages/agent-factory/src/workspace/workspaces.ts:100-105` |
| [`updateWorkspace`](#interface-updateWorkspace) | function | ×6 | ×12 | `change` applied to the record `id` (exact) under its lock, and written. | `packages/agent-factory/src/workspace/workspaces.ts:120-122` |
| [`restingState`](#interface-restingState) | constant | ×4 | ×5 | The state of a workspace no job holds: `conflict` while markers remain, else `open`. | `packages/agent-factory/src/workspace/workspaces.ts:92` |
| [`workspaceView`](#interface-workspaceView) | function | ×3 | ×10 | The published view: `base` and `behind` from git, `cost` the sum of `costs`, `repo` the primary checkout as… | `packages/agent-factory/src/workspace/workspaces.ts:125-129` |
| [`isPublishedTarget`](#interface-isPublishedTarget) | function | ×2 | ×2 | Whether landing on `target` publishes the work (push, `hooks.after_land`): only the default branch does, any other one… | `packages/agent-factory/src/workspace/workspaces.ts:179-181` |
| [`releaseWorkspace`](#interface-releaseWorkspace) | function | ×2 | ×2 | Frees the workspace's slot; its open work committed onto its branch first unless it landed. The branch stays while it… | `packages/agent-factory/src/workspace/workspaces.ts:239-249` |
| [`requireTargetBranch`](#interface-requireTargetBranch) | function | ×2 | ×2 | Refuses a workspace whose target branch was deleted since it opened: nothing to review against or land on. | `packages/agent-factory/src/workspace/workspaces.ts:184-187` |
| [`withWorkspace`](#interface-withWorkspace) | function | ×2 | ×4 | `act` on the record `id` (exact), read under its lock that is held until `act` ends; `save` writes a changed record. | `packages/agent-factory/src/workspace/workspaces.ts:108-117` |
| [`FullRun`](#interface-FullRun) | type | ×1 | ×4 |  | `packages/agent-factory/src/workspace/workspaces.ts:32` |
| [`fixTaskLockPath`](#interface-fixTaskLockPath) | constant | ×1 | ×1 | Held while a full run of `repo` looks for its unfinished fix task or starts one. | `packages/agent-factory/src/workspace/workspaces.ts:73` |
| [`fullRunLockPath`](#interface-fullRunLockPath) | constant | ×1 | ×1 | Held by the runner that follows the workspace's full run. | `packages/agent-factory/src/workspace/workspaces.ts:71` |
| [`openWorkspace`](#interface-openWorkspace) | function | ×1 | ×1 | A new workspace in state `open`; `repo` a primary checkout registered with `repos.add`, `target` the branch it forks… | `packages/agent-factory/src/workspace/workspaces.ts:194-233` |
| [`renameWorkspaceBranch`](#interface-renameWorkspaceBranch) | function | ×1 | ×1 | Renames the workspace's branch (`git branch -m`: its worktree follows). Refused while it lands or is reviewed (both… | `packages/agent-factory/src/workspace/workspaces.ts:255-270` |
| [`storeCommitMessage`](#interface-storeCommitMessage) | function | ×1 | ×1 | Stores the message the workspace's landing commits, replacing an earlier one. Refused while it lands and once it ended. | `packages/agent-factory/src/workspace/workspaces.ts:273-282` |
| [`workspaceTargets`](#interface-workspaceTargets) | function | ×1 | ×1 | The local branches of `repo` that hold a `factory.yaml`, the last committed first, without those a pi-slot has checked… | `packages/agent-factory/src/workspace/workspaces.ts:167-176` |
| [`workspacesDir`](#interface-workspacesDir) | constant | ×1 | ×1 |  | `packages/agent-factory/src/workspace/workspaces.ts:67` |
| [`WorkspaceTargets`](#interface-WorkspaceTargets) | interface | ×0 | ×0 | The branches a workspace can fork from and land on; `current` is the one it takes when none is named. | `packages/agent-factory/src/workspace/workspaces.ts:155-158` |

<a id="interface-WorkspaceRecord"></a>

**`WorkspaceRecord`** · `packages/agent-factory/src/workspace/workspaces.ts:34-60` · interface · ×7 files · ×38 uses

```ts
export interface WorkspaceRecord
```

<a id="interface-findWorkspace"></a>

**`findWorkspace`** · `packages/agent-factory/src/workspace/workspaces.ts:95-97` · function · ×7 files · ×17 uses

```ts
export async function findWorkspace(id: string): Promise<WorkspaceRecord>
```

By id or a unique prefix; `not_found` else.

<a id="interface-listWorkspaces"></a>

**`listWorkspaces`** · `packages/agent-factory/src/workspace/workspaces.ts:100-105` · function · ×6 files · ×6 uses

```ts
export async function listWorkspaces(filter: { repo?: string; owner?: string } = {}): Promise<WorkspaceRecord[]>
```

The workspaces that hold a worktree, oldest first; `repo` a primary checkout.

<a id="interface-updateWorkspace"></a>

**`updateWorkspace`** · `packages/agent-factory/src/workspace/workspaces.ts:120-122` · function · ×6 files · ×12 uses

```ts
export function updateWorkspace(id: string, change: (record: WorkspaceRecord) => WorkspaceRecord): Promise<WorkspaceRecord>
```

`change` applied to the record `id` (exact) under its lock, and written.

<a id="interface-restingState"></a>

**`restingState`** · `packages/agent-factory/src/workspace/workspaces.ts:92` · constant · ×4 files · ×5 uses

```ts
export const restingState
```

The state of a workspace no job holds: `conflict` while markers remain, else `open`.

<a id="interface-workspaceView"></a>

**`workspaceView`** · `packages/agent-factory/src/workspace/workspaces.ts:125-129` · function · ×3 files · ×10 uses

```ts
export async function workspaceView(record: WorkspaceRecord): Promise<WorkspaceView>
```

The published view: `base` and `behind` from git, `cost` the sum of `costs`, `repo` the primary checkout as `repos.list` names it.

<a id="interface-isPublishedTarget"></a>

**`isPublishedTarget`** · `packages/agent-factory/src/workspace/workspaces.ts:179-181` · function · ×2 files · ×2 uses

```ts
export async function isPublishedTarget({ repo, target }: Pick<WorkspaceRecord, "repo" | "target">): Promise<boolean>
```

Whether landing on `target` publishes the work (push, `hooks.after_land`): only the default branch does, any other one stays local.

<a id="interface-releaseWorkspace"></a>

**`releaseWorkspace`** · `packages/agent-factory/src/workspace/workspaces.ts:239-249` · function · ×2 files · ×2 uses

```ts
export async function releaseWorkspace(id: string): Promise<WorkspaceRecord>
```

Frees the workspace's slot; its open work committed onto its branch first unless it landed. The branch stays while
it holds commits its target lacks. Idempotent; refused while it lands. Under the record's lock: no land starts meanwhile.

<a id="interface-requireTargetBranch"></a>

**`requireTargetBranch`** · `packages/agent-factory/src/workspace/workspaces.ts:184-187` · function · ×2 files · ×2 uses

```ts
export async function requireTargetBranch({ id, repo, branch, target }: WorkspaceRecord): Promise<void>
```

Refuses a workspace whose target branch was deleted since it opened: nothing to review against or land on.

<a id="interface-withWorkspace"></a>

**`withWorkspace`** · `packages/agent-factory/src/workspace/workspaces.ts:108-117` · function · ×2 files · ×4 uses

```ts
export async function withWorkspace<T>(
  id: string,
  act: (record: WorkspaceRecord, save: (changed: WorkspaceRecord) => Promise<WorkspaceRecord>) => Promise<T>,
): Promise<T>
```

`act` on the record `id` (exact), read under its lock that is held until `act` ends; `save` writes a changed record.

<a id="interface-FullRun"></a>

**`FullRun`** · `packages/agent-factory/src/workspace/workspaces.ts:32` · type · ×1 files · ×4 uses

```ts
export type FullRun
```

<a id="interface-fixTaskLockPath"></a>

**`fixTaskLockPath`** · `packages/agent-factory/src/workspace/workspaces.ts:73` · constant · ×1 files · ×1 uses

```ts
export const fixTaskLockPath
```

Held while a full run of `repo` looks for its unfinished fix task or starts one.

<a id="interface-fullRunLockPath"></a>

**`fullRunLockPath`** · `packages/agent-factory/src/workspace/workspaces.ts:71` · constant · ×1 files · ×1 uses

```ts
export const fullRunLockPath
```

Held by the runner that follows the workspace's full run.

<a id="interface-openWorkspace"></a>

**`openWorkspace`** · `packages/agent-factory/src/workspace/workspaces.ts:194-233` · function · ×1 files · ×1 uses

```ts
export async function openWorkspace(input: { repo: string; title: string; owner?: string; target?: string }): Promise<WorkspaceRecord>
```

A new workspace in state `open`; `repo` a primary checkout registered with `repos.add`, `target` the branch it forks from and lands on.

<a id="interface-renameWorkspaceBranch"></a>

**`renameWorkspaceBranch`** · `packages/agent-factory/src/workspace/workspaces.ts:255-270` · function · ×1 files · ×1 uses

```ts
export async function renameWorkspaceBranch(id: string, branch: string): Promise<WorkspaceRecord>
```

Renames the workspace's branch (`git branch -m`: its worktree follows). Refused while it lands or is reviewed (both
jobs read the branch), once it ended, for a name git refuses and for a branch that exists. Under the record's lock.

<a id="interface-storeCommitMessage"></a>

**`storeCommitMessage`** · `packages/agent-factory/src/workspace/workspaces.ts:273-282` · function · ×1 files · ×1 uses

```ts
export async function storeCommitMessage(id: string, message: string): Promise<WorkspaceRecord>
```

Stores the message the workspace's landing commits, replacing an earlier one. Refused while it lands and once it ended.

<a id="interface-workspaceTargets"></a>

**`workspaceTargets`** · `packages/agent-factory/src/workspace/workspaces.ts:167-176` · function · ×1 files · ×1 uses

```ts
export async function workspaceTargets(repo: string): Promise<WorkspaceTargets>
```

The local branches of `repo` that hold a `factory.yaml`, the last committed first, without those a pi-slot has checked
out: they belong to a running task or workspace. `current` is the primary checkout's branch, else the default branch.

<a id="interface-workspacesDir"></a>

**`workspacesDir`** · `packages/agent-factory/src/workspace/workspaces.ts:67` · constant · ×1 files · ×1 uses

```ts
export const workspacesDir
```

<a id="interface-WorkspaceTargets"></a>

**`WorkspaceTargets`** · `packages/agent-factory/src/workspace/workspaces.ts:155-158` · interface · ×0 files · ×0 uses

```ts
export interface WorkspaceTargets
```

The branches a workspace can fork from and land on; `current` is the one it takes when none is named.
