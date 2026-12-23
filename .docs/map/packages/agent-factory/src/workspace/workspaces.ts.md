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
- [`packages/agent-factory/src/workspace/workspace-full-run.ts`](workspace-full-run.ts.md)
- [`packages/agent-factory/src/workspace/workspace-land.ts`](workspace-land.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review-runner.ts`](workspace-review-runner.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review.ts`](workspace-review.ts.md)
- [`packages/agent-factory/src/workspace/workspace-sync.ts`](workspace-sync.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`findWorkspace`](#interface-findWorkspace) | function | ×7 | ×15 | By id or a unique prefix; `not_found` else. | `packages/agent-factory/src/workspace/workspaces.ts:91-93` |
| [`WorkspaceRecord`](#interface-WorkspaceRecord) | interface | ×6 | ×29 |  | `packages/agent-factory/src/workspace/workspaces.ts:34-56` |
| [`updateWorkspace`](#interface-updateWorkspace) | function | ×5 | ×11 | `change` applied to the record `id` (exact) under its lock, and written. | `packages/agent-factory/src/workspace/workspaces.ts:116-118` |
| [`listWorkspaces`](#interface-listWorkspaces) | function | ×4 | ×4 | The workspaces that hold a worktree, oldest first; `repo` a primary checkout. | `packages/agent-factory/src/workspace/workspaces.ts:96-101` |
| [`restingState`](#interface-restingState) | constant | ×4 | ×5 | The state of a workspace no job holds: `conflict` while markers remain, else `open`. | `packages/agent-factory/src/workspace/workspaces.ts:88` |
| [`workspaceView`](#interface-workspaceView) | function | ×3 | ×10 | The published view: `base` and `behind` from git, `cost` the sum of `costs`, `repo` the primary checkout as… | `packages/agent-factory/src/workspace/workspaces.ts:121-125` |
| [`isPublishedTarget`](#interface-isPublishedTarget) | function | ×2 | ×2 | Whether landing on `target` publishes the work (push, `hooks.after_land`): only the default branch does, any other one… | `packages/agent-factory/src/workspace/workspaces.ts:175-177` |
| [`releaseWorkspace`](#interface-releaseWorkspace) | function | ×2 | ×2 | Frees the workspace's slot; its open work committed onto its branch first unless it landed. The branch stays while it… | `packages/agent-factory/src/workspace/workspaces.ts:235-245` |
| [`requireTargetBranch`](#interface-requireTargetBranch) | function | ×2 | ×2 | Refuses a workspace whose target branch was deleted since it opened: nothing to review against or land on. | `packages/agent-factory/src/workspace/workspaces.ts:180-183` |
| [`FullRun`](#interface-FullRun) | type | ×1 | ×4 |  | `packages/agent-factory/src/workspace/workspaces.ts:32` |
| [`fixTaskLockPath`](#interface-fixTaskLockPath) | constant | ×1 | ×1 | Held while a full run of `repo` looks for its unfinished fix task or starts one. | `packages/agent-factory/src/workspace/workspaces.ts:69` |
| [`fullRunLockPath`](#interface-fullRunLockPath) | constant | ×1 | ×1 | Held by the runner that follows the workspace's full run. | `packages/agent-factory/src/workspace/workspaces.ts:67` |
| [`openWorkspace`](#interface-openWorkspace) | function | ×1 | ×1 | A new workspace in state `open`; `repo` a primary checkout registered with `repos.add`, `target` the branch it forks… | `packages/agent-factory/src/workspace/workspaces.ts:190-229` |
| [`renameWorkspaceBranch`](#interface-renameWorkspaceBranch) | function | ×1 | ×1 | Renames the workspace's branch (`git branch -m`: its worktree follows). Refused while it lands or is reviewed (both… | `packages/agent-factory/src/workspace/workspaces.ts:251-266` |
| [`storeCommitMessage`](#interface-storeCommitMessage) | function | ×1 | ×1 | Stores the message the workspace's landing commits, replacing an earlier one. Refused while it lands and once it ended. | `packages/agent-factory/src/workspace/workspaces.ts:269-278` |
| [`withWorkspace`](#interface-withWorkspace) | function | ×1 | ×1 | `act` on the record `id` (exact), read under its lock that is held until `act` ends; `save` writes a changed record. | `packages/agent-factory/src/workspace/workspaces.ts:104-113` |
| [`workspaceTargets`](#interface-workspaceTargets) | function | ×1 | ×1 | The local branches of `repo` that hold a `factory.yaml`, the last committed first, without those a pi-slot has checked… | `packages/agent-factory/src/workspace/workspaces.ts:163-172` |
| [`WorkspaceTargets`](#interface-WorkspaceTargets) | interface | ×0 | ×0 | The branches a workspace can fork from and land on; `current` is the one it takes when none is named. | `packages/agent-factory/src/workspace/workspaces.ts:151-154` |

<a id="interface-findWorkspace"></a>

**`findWorkspace`** · `packages/agent-factory/src/workspace/workspaces.ts:91-93` · function · ×7 files · ×15 uses

```ts
export async function findWorkspace(id: string): Promise<WorkspaceRecord>
```

By id or a unique prefix; `not_found` else.

<a id="interface-WorkspaceRecord"></a>

**`WorkspaceRecord`** · `packages/agent-factory/src/workspace/workspaces.ts:34-56` · interface · ×6 files · ×29 uses

```ts
export interface WorkspaceRecord
```

<a id="interface-updateWorkspace"></a>

**`updateWorkspace`** · `packages/agent-factory/src/workspace/workspaces.ts:116-118` · function · ×5 files · ×11 uses

```ts
export function updateWorkspace(id: string, change: (record: WorkspaceRecord) => WorkspaceRecord): Promise<WorkspaceRecord>
```

`change` applied to the record `id` (exact) under its lock, and written.

<a id="interface-listWorkspaces"></a>

**`listWorkspaces`** · `packages/agent-factory/src/workspace/workspaces.ts:96-101` · function · ×4 files · ×4 uses

```ts
export async function listWorkspaces(filter: { repo?: string; owner?: string } = {}): Promise<WorkspaceRecord[]>
```

The workspaces that hold a worktree, oldest first; `repo` a primary checkout.

<a id="interface-restingState"></a>

**`restingState`** · `packages/agent-factory/src/workspace/workspaces.ts:88` · constant · ×4 files · ×5 uses

```ts
export const restingState
```

The state of a workspace no job holds: `conflict` while markers remain, else `open`.

<a id="interface-workspaceView"></a>

**`workspaceView`** · `packages/agent-factory/src/workspace/workspaces.ts:121-125` · function · ×3 files · ×10 uses

```ts
export async function workspaceView(record: WorkspaceRecord): Promise<WorkspaceView>
```

The published view: `base` and `behind` from git, `cost` the sum of `costs`, `repo` the primary checkout as `repos.list` names it.

<a id="interface-isPublishedTarget"></a>

**`isPublishedTarget`** · `packages/agent-factory/src/workspace/workspaces.ts:175-177` · function · ×2 files · ×2 uses

```ts
export async function isPublishedTarget({ repo, target }: Pick<WorkspaceRecord, "repo" | "target">): Promise<boolean>
```

Whether landing on `target` publishes the work (push, `hooks.after_land`): only the default branch does, any other one stays local.

<a id="interface-releaseWorkspace"></a>

**`releaseWorkspace`** · `packages/agent-factory/src/workspace/workspaces.ts:235-245` · function · ×2 files · ×2 uses

```ts
export async function releaseWorkspace(id: string): Promise<WorkspaceRecord>
```

Frees the workspace's slot; its open work committed onto its branch first unless it landed. The branch stays while
it holds commits its target lacks. Idempotent; refused while it lands. Under the record's lock: no land starts meanwhile.

<a id="interface-requireTargetBranch"></a>

**`requireTargetBranch`** · `packages/agent-factory/src/workspace/workspaces.ts:180-183` · function · ×2 files · ×2 uses

```ts
export async function requireTargetBranch({ id, repo, branch, target }: WorkspaceRecord): Promise<void>
```

Refuses a workspace whose target branch was deleted since it opened: nothing to review against or land on.

<a id="interface-FullRun"></a>

**`FullRun`** · `packages/agent-factory/src/workspace/workspaces.ts:32` · type · ×1 files · ×4 uses

```ts
export type FullRun
```

<a id="interface-fixTaskLockPath"></a>

**`fixTaskLockPath`** · `packages/agent-factory/src/workspace/workspaces.ts:69` · constant · ×1 files · ×1 uses

```ts
export const fixTaskLockPath
```

Held while a full run of `repo` looks for its unfinished fix task or starts one.

<a id="interface-fullRunLockPath"></a>

**`fullRunLockPath`** · `packages/agent-factory/src/workspace/workspaces.ts:67` · constant · ×1 files · ×1 uses

```ts
export const fullRunLockPath
```

Held by the runner that follows the workspace's full run.

<a id="interface-openWorkspace"></a>

**`openWorkspace`** · `packages/agent-factory/src/workspace/workspaces.ts:190-229` · function · ×1 files · ×1 uses

```ts
export async function openWorkspace(input: { repo: string; title: string; owner?: string; target?: string }): Promise<WorkspaceRecord>
```

A new workspace in state `open`; `repo` a primary checkout registered with `repos.add`, `target` the branch it forks from and lands on.

<a id="interface-renameWorkspaceBranch"></a>

**`renameWorkspaceBranch`** · `packages/agent-factory/src/workspace/workspaces.ts:251-266` · function · ×1 files · ×1 uses

```ts
export async function renameWorkspaceBranch(id: string, branch: string): Promise<WorkspaceRecord>
```

Renames the workspace's branch (`git branch -m`: its worktree follows). Refused while it lands or is reviewed (both
jobs read the branch), once it ended, for a name git refuses and for a branch that exists. Under the record's lock.

<a id="interface-storeCommitMessage"></a>

**`storeCommitMessage`** · `packages/agent-factory/src/workspace/workspaces.ts:269-278` · function · ×1 files · ×1 uses

```ts
export async function storeCommitMessage(id: string, message: string): Promise<WorkspaceRecord>
```

Stores the message the workspace's landing commits, replacing an earlier one. Refused while it lands and once it ended.

<a id="interface-withWorkspace"></a>

**`withWorkspace`** · `packages/agent-factory/src/workspace/workspaces.ts:104-113` · function · ×1 files · ×1 uses

```ts
export async function withWorkspace<T>(
  id: string,
  act: (record: WorkspaceRecord, save: (changed: WorkspaceRecord) => Promise<WorkspaceRecord>) => Promise<T>,
): Promise<T>
```

`act` on the record `id` (exact), read under its lock that is held until `act` ends; `save` writes a changed record.

<a id="interface-workspaceTargets"></a>

**`workspaceTargets`** · `packages/agent-factory/src/workspace/workspaces.ts:163-172` · function · ×1 files · ×1 uses

```ts
export async function workspaceTargets(repo: string): Promise<WorkspaceTargets>
```

The local branches of `repo` that hold a `factory.yaml`, the last committed first, without those a pi-slot has checked
out: they belong to a running task or workspace. `current` is the primary checkout's branch, else the default branch.

<a id="interface-WorkspaceTargets"></a>

**`WorkspaceTargets`** · `packages/agent-factory/src/workspace/workspaces.ts:151-154` · interface · ×0 files · ×0 uses

```ts
export interface WorkspaceTargets
```

The branches a workspace can fork from and land on; `current` is the one it takes when none is named.
