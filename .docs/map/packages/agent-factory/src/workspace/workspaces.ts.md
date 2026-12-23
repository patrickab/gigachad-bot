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
| [`findWorkspace`](#interface-findWorkspace) | function | ×7 | ×15 | By id or a unique prefix; `not_found` else. | `packages/agent-factory/src/workspace/workspaces.ts:90-92` |
| [`WorkspaceRecord`](#interface-WorkspaceRecord) | interface | ×6 | ×29 |  | `packages/agent-factory/src/workspace/workspaces.ts:34-54` |
| [`updateWorkspace`](#interface-updateWorkspace) | function | ×5 | ×11 | `change` applied to the record `id` (exact) under its lock, and written. | `packages/agent-factory/src/workspace/workspaces.ts:115-117` |
| [`listWorkspaces`](#interface-listWorkspaces) | function | ×4 | ×4 | The workspaces that hold a worktree, oldest first; `repo` a primary checkout. | `packages/agent-factory/src/workspace/workspaces.ts:95-100` |
| [`restingState`](#interface-restingState) | constant | ×4 | ×5 | The state of a workspace no job holds: `conflict` while markers remain, else `open`. | `packages/agent-factory/src/workspace/workspaces.ts:87` |
| [`workspaceView`](#interface-workspaceView) | function | ×3 | ×10 | The published view: `base` and `behind` from git, `releasesAt` from `workspaceIdleDays`, `cost` the sum of `costs`,… | `packages/agent-factory/src/workspace/workspaces.ts:124-129` |
| [`releaseWorkspace`](#interface-releaseWorkspace) | function | ×2 | ×2 | Frees the workspace's slot; its open work committed onto its branch first unless it landed. The branch stays while it… | `packages/agent-factory/src/workspace/workspaces.ts:197-207` |
| [`FullRun`](#interface-FullRun) | type | ×1 | ×4 |  | `packages/agent-factory/src/workspace/workspaces.ts:32` |
| [`fixTaskLockPath`](#interface-fixTaskLockPath) | constant | ×1 | ×1 | Held while a full run of `repo` looks for its unfinished fix task or starts one. | `packages/agent-factory/src/workspace/workspaces.ts:68` |
| [`fullRunLockPath`](#interface-fullRunLockPath) | constant | ×1 | ×1 | Held by the runner that follows the workspace's full run. | `packages/agent-factory/src/workspace/workspaces.ts:66` |
| [`openWorkspace`](#interface-openWorkspace) | function | ×1 | ×1 | A new workspace in state `open`; `repo` a primary checkout registered with `repos.add`. | `packages/agent-factory/src/workspace/workspaces.ts:152-191` |
| [`releaseIdleWorkspaces`](#interface-releaseIdleWorkspaces) | function | ×1 | ×2 | Releases every open workspace idle longer than its repository's `workspaceIdleDays`; one landing or reviewing waits for… | `packages/agent-factory/src/workspace/workspaces.ts:257-265` |
| [`renameWorkspaceBranch`](#interface-renameWorkspaceBranch) | function | ×1 | ×1 | Renames the workspace's branch (`git branch -m`: its worktree follows). Refused while it lands or is reviewed (both… | `packages/agent-factory/src/workspace/workspaces.ts:213-228` |
| [`storeCommitMessage`](#interface-storeCommitMessage) | function | ×1 | ×1 | Stores the message the workspace's landing commits, replacing an earlier one. Refused while it lands and once it ended. | `packages/agent-factory/src/workspace/workspaces.ts:231-240` |
| [`withWorkspace`](#interface-withWorkspace) | function | ×1 | ×1 | `act` on the record `id` (exact), read under its lock that is held until `act` ends; `save` writes a changed record. | `packages/agent-factory/src/workspace/workspaces.ts:103-112` |

<a id="interface-findWorkspace"></a>

**`findWorkspace`** · `packages/agent-factory/src/workspace/workspaces.ts:90-92` · function · ×7 files · ×15 uses

```ts
export async function findWorkspace(id: string): Promise<WorkspaceRecord>
```

By id or a unique prefix; `not_found` else.

<a id="interface-WorkspaceRecord"></a>

**`WorkspaceRecord`** · `packages/agent-factory/src/workspace/workspaces.ts:34-54` · interface · ×6 files · ×29 uses

```ts
export interface WorkspaceRecord
```

<a id="interface-updateWorkspace"></a>

**`updateWorkspace`** · `packages/agent-factory/src/workspace/workspaces.ts:115-117` · function · ×5 files · ×11 uses

```ts
export function updateWorkspace(id: string, change: (record: WorkspaceRecord) => WorkspaceRecord): Promise<WorkspaceRecord>
```

`change` applied to the record `id` (exact) under its lock, and written.

<a id="interface-listWorkspaces"></a>

**`listWorkspaces`** · `packages/agent-factory/src/workspace/workspaces.ts:95-100` · function · ×4 files · ×4 uses

```ts
export async function listWorkspaces(filter: { repo?: string; owner?: string } = {}): Promise<WorkspaceRecord[]>
```

The workspaces that hold a worktree, oldest first; `repo` a primary checkout.

<a id="interface-restingState"></a>

**`restingState`** · `packages/agent-factory/src/workspace/workspaces.ts:87` · constant · ×4 files · ×5 uses

```ts
export const restingState
```

The state of a workspace no job holds: `conflict` while markers remain, else `open`.

<a id="interface-workspaceView"></a>

**`workspaceView`** · `packages/agent-factory/src/workspace/workspaces.ts:124-129` · function · ×3 files · ×10 uses

```ts
export async function workspaceView(record: WorkspaceRecord): Promise<WorkspaceView>
```

The published view: `base` and `behind` from git, `releasesAt` from `workspaceIdleDays`, `cost` the sum of `costs`, `repo` the primary checkout as `repos.list` names it.

<a id="interface-releaseWorkspace"></a>

**`releaseWorkspace`** · `packages/agent-factory/src/workspace/workspaces.ts:197-207` · function · ×2 files · ×2 uses

```ts
export async function releaseWorkspace(id: string): Promise<WorkspaceRecord>
```

Frees the workspace's slot; its open work committed onto its branch first unless it landed. The branch stays while
it holds commits its target lacks. Idempotent; refused while it lands. Under the record's lock: no land starts meanwhile.

<a id="interface-FullRun"></a>

**`FullRun`** · `packages/agent-factory/src/workspace/workspaces.ts:32` · type · ×1 files · ×4 uses

```ts
export type FullRun
```

<a id="interface-fixTaskLockPath"></a>

**`fixTaskLockPath`** · `packages/agent-factory/src/workspace/workspaces.ts:68` · constant · ×1 files · ×1 uses

```ts
export const fixTaskLockPath
```

Held while a full run of `repo` looks for its unfinished fix task or starts one.

<a id="interface-fullRunLockPath"></a>

**`fullRunLockPath`** · `packages/agent-factory/src/workspace/workspaces.ts:66` · constant · ×1 files · ×1 uses

```ts
export const fullRunLockPath
```

Held by the runner that follows the workspace's full run.

<a id="interface-openWorkspace"></a>

**`openWorkspace`** · `packages/agent-factory/src/workspace/workspaces.ts:152-191` · function · ×1 files · ×1 uses

```ts
export async function openWorkspace(input: { repo: string; title: string; owner?: string }): Promise<WorkspaceRecord>
```

A new workspace in state `open`; `repo` a primary checkout registered with `repos.add`.

<a id="interface-releaseIdleWorkspaces"></a>

**`releaseIdleWorkspaces`** · `packages/agent-factory/src/workspace/workspaces.ts:257-265` · function · ×1 files · ×2 uses

```ts
export async function releaseIdleWorkspaces(): Promise<void>
```

Releases every open workspace idle longer than its repository's `workspaceIdleDays`; one landing or reviewing waits for its job. Nothing for a sandbox.

<a id="interface-renameWorkspaceBranch"></a>

**`renameWorkspaceBranch`** · `packages/agent-factory/src/workspace/workspaces.ts:213-228` · function · ×1 files · ×1 uses

```ts
export async function renameWorkspaceBranch(id: string, branch: string): Promise<WorkspaceRecord>
```

Renames the workspace's branch (`git branch -m`: its worktree follows). Refused while it lands or is reviewed (both
jobs read the branch), once it ended, for a name git refuses and for a branch that exists. Under the record's lock.

<a id="interface-storeCommitMessage"></a>

**`storeCommitMessage`** · `packages/agent-factory/src/workspace/workspaces.ts:231-240` · function · ×1 files · ×1 uses

```ts
export async function storeCommitMessage(id: string, message: string): Promise<WorkspaceRecord>
```

Stores the message the workspace's landing commits, replacing an earlier one. Refused while it lands and once it ended.

<a id="interface-withWorkspace"></a>

**`withWorkspace`** · `packages/agent-factory/src/workspace/workspaces.ts:103-112` · function · ×1 files · ×1 uses

```ts
export async function withWorkspace<T>(
  id: string,
  act: (record: WorkspaceRecord, save: (changed: WorkspaceRecord) => Promise<WorkspaceRecord>) => Promise<T>,
): Promise<T>
```

`act` on the record `id` (exact), read under its lock that is held until `act` ends; `save` writes a changed record.
