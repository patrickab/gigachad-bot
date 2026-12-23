# `packages/agent-factory/src/workspace`

Long-lived worktrees that agents outside the factory work in: opening, syncing, reviewing, landing, releasing.

An outside host such as gigachad keeps one workspace per thread, so its agent gets a branch of its own and the factory's gates. Landing and review run as background jobs; an interrupted one is started again when the workspace is next read, except when a sandbox (an app's preview) reads it. After a landing the same job runs the repository's full gates on the landed commit; a failure there never undoes the landing but starts one task that repairs the target.

## Boundaries

- May import base, pool, agents, task, wave and plan; those must not import it

## Parent

- [`packages/agent-factory/src/`](../src.md)

## Contents

| Name                                                                    | Description |
| ----------------------------------------------------------------------- | --- |
| [`workspace-full-run.ts`](workspace/workspace-full-run.ts.md)           | The full run after a landing (contract `workspace-full-run`): `merge_gates` on the landed commit as a gate proof, and… |
| [`workspace-land-runner.ts`](workspace/workspace-land-runner.ts.md)     | `bun workspace-land-runner.ts &lt;workspace id>`: the detached runner of one workspace's land job (`landJob`). `startLand`… |
| [`workspace-land.ts`](workspace/workspace-land.ts.md)                   | `workspaces.land`: lands a workspace's work on its target as a detached job (`landJob`, runner… |
| [`workspace-review-runner.ts`](workspace/workspace-review-runner.ts.md) | `bun workspace-review-runner.ts &lt;workspace id>`: the detached runner of one workspace review (`workspace-review.ts`… |
| [`workspace-review.ts`](workspace/workspace-review.ts.md)               | `workspaces.review`: the factory reviewer judges a workspace's diff against its base, as a detached job (contract… |
| [`workspace-sync.ts`](workspace/workspace-sync.ts.md)                   | `workspaces.sync`: brings the target's green tip into a workspace's worktree at its agent's turn boundary (contract… |
| [`workspaces.ts`](workspace/workspaces.ts.md)                           | Workspaces (contract `workspaces`): the record of an outside agent's long-lived worktree, its store and its open and… |

## Imports from

- [`packages/agent-factory/src/`](../src.md)
- [`packages/agent-factory/src/agents/`](agents.md)
- [`packages/agent-factory/src/base/`](base.md)
- [`packages/agent-factory/src/plan/`](plan.md)
- [`packages/agent-factory/src/pool/`](pool.md)
- [`packages/agent-factory/src/task/`](task.md)
- [`packages/agent-factory/src/wave/`](wave.md)

## Imported by

- [`packages/agent-factory/src/actions/`](actions.md)
- [`packages/agent-factory/src/views/`](views.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`workspaceView`](workspace/workspaces.ts.md#interface-workspaceView) | function | ×3 | ×10 | The published view: `base` and `behind` from git, `releasesAt` from `workspaceIdleDays`, `cost` the sum of `costs`,… | `packages/agent-factory/src/workspace/workspaces.ts:124-129` |
| [`findWorkspace`](workspace/workspaces.ts.md#interface-findWorkspace) | function | ×2 | ×6 | By id or a unique prefix; `not_found` else. | `packages/agent-factory/src/workspace/workspaces.ts:90-92` |
| [`listWorkspaces`](workspace/workspaces.ts.md#interface-listWorkspaces) | function | ×2 | ×2 | The workspaces that hold a worktree, oldest first; `repo` a primary checkout. | `packages/agent-factory/src/workspace/workspaces.ts:95-100` |
| [`resumeWorkspaceJob`](workspace/workspace-land.ts.md#interface-resumeWorkspaceJob) | function | ×2 | ×3 | Starts the interrupted job of a `landing` or `reviewing` record again; nothing for any other, nor for a sandbox. | `packages/agent-factory/src/workspace/workspace-land.ts:93-97` |
| [`WorkspaceRecord`](workspace/workspaces.ts.md#interface-WorkspaceRecord) | interface | ×1 | ×1 |  | `packages/agent-factory/src/workspace/workspaces.ts:34-54` |
| [`openWorkspace`](workspace/workspaces.ts.md#interface-openWorkspace) | function | ×1 | ×1 | A new workspace in state `open`; `repo` a primary checkout registered with `repos.add`. | `packages/agent-factory/src/workspace/workspaces.ts:152-191` |
| [`releaseIdleWorkspaces`](workspace/workspaces.ts.md#interface-releaseIdleWorkspaces) | function | ×1 | ×2 | Releases every open workspace idle longer than its repository's `workspaceIdleDays`; one landing or reviewing waits for… | `packages/agent-factory/src/workspace/workspaces.ts:257-265` |
| [`releaseWorkspace`](workspace/workspaces.ts.md#interface-releaseWorkspace) | function | ×1 | ×1 | Frees the workspace's slot; its open work committed onto its branch first unless it landed. The branch stays while it… | `packages/agent-factory/src/workspace/workspaces.ts:197-207` |
| [`renameWorkspaceBranch`](workspace/workspaces.ts.md#interface-renameWorkspaceBranch) | function | ×1 | ×1 | Renames the workspace's branch (`git branch -m`: its worktree follows). Refused while it lands or is reviewed (both… | `packages/agent-factory/src/workspace/workspaces.ts:213-228` |
| [`startLand`](workspace/workspace-land.ts.md#interface-startLand) | function | ×1 | ×1 | Puts the workspace in state `landing` at once and starts its land job. | `packages/agent-factory/src/workspace/workspace-land.ts:58-79` |
| [`startReview`](workspace/workspace-review.ts.md#interface-startReview) | function | ×1 | ×1 | Puts the workspace in state `reviewing` with its review running at once and starts the review job; a blank `brief`… | `packages/agent-factory/src/workspace/workspace-review.ts:42-70` |
| [`storeCommitMessage`](workspace/workspaces.ts.md#interface-storeCommitMessage) | function | ×1 | ×1 | Stores the message the workspace's landing commits, replacing an earlier one. Refused while it lands and once it ended. | `packages/agent-factory/src/workspace/workspaces.ts:231-240` |
| [`syncWorkspace`](workspace/workspace-sync.ts.md#interface-syncWorkspace) | function | ×1 | ×1 |  | `packages/agent-factory/src/workspace/workspace-sync.ts:24-42` |
| [`updateWorkspace`](workspace/workspaces.ts.md#interface-updateWorkspace) | function | ×1 | ×1 | `change` applied to the record `id` (exact) under its lock, and written. | `packages/agent-factory/src/workspace/workspaces.ts:115-117` |

**`workspaceView`** · `packages/agent-factory/src/workspace/workspaces.ts:124-129` · function · ×3 files · ×10 uses

```ts
export async function workspaceView(record: WorkspaceRecord): Promise<WorkspaceView>
```

The published view: `base` and `behind` from git, `releasesAt` from `workspaceIdleDays`, `cost` the sum of `costs`, `repo` the primary checkout as `repos.list` names it.

**`findWorkspace`** · `packages/agent-factory/src/workspace/workspaces.ts:90-92` · function · ×2 files · ×6 uses

```ts
export async function findWorkspace(id: string): Promise<WorkspaceRecord>
```

By id or a unique prefix; `not_found` else.

**`listWorkspaces`** · `packages/agent-factory/src/workspace/workspaces.ts:95-100` · function · ×2 files · ×2 uses

```ts
export async function listWorkspaces(filter: { repo?: string; owner?: string } = {}): Promise<WorkspaceRecord[]>
```

The workspaces that hold a worktree, oldest first; `repo` a primary checkout.

**`resumeWorkspaceJob`** · `packages/agent-factory/src/workspace/workspace-land.ts:93-97` · function · ×2 files · ×3 uses

```ts
export async function resumeWorkspaceJob(record: WorkspaceRecord, env: RunnerEnv): Promise<void>
```

Starts the interrupted job of a `landing` or `reviewing` record again; nothing for any other, nor for a sandbox.

**`WorkspaceRecord`** · `packages/agent-factory/src/workspace/workspaces.ts:34-54` · interface · ×1 files · ×1 uses

```ts
export interface WorkspaceRecord
```

**`openWorkspace`** · `packages/agent-factory/src/workspace/workspaces.ts:152-191` · function · ×1 files · ×1 uses

```ts
export async function openWorkspace(input: { repo: string; title: string; owner?: string }): Promise<WorkspaceRecord>
```

A new workspace in state `open`; `repo` a primary checkout registered with `repos.add`.

**`releaseIdleWorkspaces`** · `packages/agent-factory/src/workspace/workspaces.ts:257-265` · function · ×1 files · ×2 uses

```ts
export async function releaseIdleWorkspaces(): Promise<void>
```

Releases every open workspace idle longer than its repository's `workspaceIdleDays`; one landing or reviewing waits for its job. Nothing for a sandbox.

**`releaseWorkspace`** · `packages/agent-factory/src/workspace/workspaces.ts:197-207` · function · ×1 files · ×1 uses

```ts
export async function releaseWorkspace(id: string): Promise<WorkspaceRecord>
```

Frees the workspace's slot; its open work committed onto its branch first unless it landed. The branch stays while
it holds commits its target lacks. Idempotent; refused while it lands. Under the record's lock: no land starts meanwhile.

**`renameWorkspaceBranch`** · `packages/agent-factory/src/workspace/workspaces.ts:213-228` · function · ×1 files · ×1 uses

```ts
export async function renameWorkspaceBranch(id: string, branch: string): Promise<WorkspaceRecord>
```

Renames the workspace's branch (`git branch -m`: its worktree follows). Refused while it lands or is reviewed (both
jobs read the branch), once it ended, for a name git refuses and for a branch that exists. Under the record's lock.

**`startLand`** · `packages/agent-factory/src/workspace/workspace-land.ts:58-79` · function · ×1 files · ×1 uses

```ts
export async function startLand(id: string, env: RunnerEnv): Promise<WorkspaceRecord>
```

Puts the workspace in state `landing` at once and starts its land job.

**`startReview`** · `packages/agent-factory/src/workspace/workspace-review.ts:42-70` · function · ×1 files · ×1 uses

```ts
export async function startReview(id: string, brief: string | undefined, env: RunnerEnv): Promise<WorkspaceRecord>
```

Puts the workspace in state `reviewing` with its review running at once and starts the review job; a blank `brief` counts as none.

**`storeCommitMessage`** · `packages/agent-factory/src/workspace/workspaces.ts:231-240` · function · ×1 files · ×1 uses

```ts
export async function storeCommitMessage(id: string, message: string): Promise<WorkspaceRecord>
```

Stores the message the workspace's landing commits, replacing an earlier one. Refused while it lands and once it ended.

**`syncWorkspace`** · `packages/agent-factory/src/workspace/workspace-sync.ts:24-42` · function · ×1 files · ×1 uses

```ts
export async function syncWorkspace(id: string, env: RunnerEnv): Promise<WorkspaceSync>
```

**`updateWorkspace`** · `packages/agent-factory/src/workspace/workspaces.ts:115-117` · function · ×1 files · ×1 uses

```ts
export function updateWorkspace(id: string, change: (record: WorkspaceRecord) => WorkspaceRecord): Promise<WorkspaceRecord>
```

`change` applied to the record `id` (exact) under its lock, and written.
