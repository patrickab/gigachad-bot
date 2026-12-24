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
| [`sync-dependents.ts`](workspace/sync-dependents.ts.md)                 | Every worktree is kept up to the branch it lands on, whichever branch that is (contract target-sync): once a branch… |
| [`target-moved-runner.ts`](workspace/target-moved-runner.ts.md)         | `bun target-moved-runner.ts &lt;repo> &lt;target>`: the detached runner `task/target-moved.ts` starts. Runs of one target… |
| [`workspace-full-run.ts`](workspace/workspace-full-run.ts.md)           | The full run after a landing (contract `workspace-full-run`): `merge_gates` on the landed commit as a gate proof, and… |
| [`workspace-land-runner.ts`](workspace/workspace-land-runner.ts.md)     | `bun workspace-land-runner.ts &lt;workspace id>`: the detached runner of one workspace's land job (`landJob`). `startLand`… |
| [`workspace-land.ts`](workspace/workspace-land.ts.md)                   | `workspaces.land`: lands a workspace's work on its target as a detached job (`landJob`, runner… |
| [`workspace-review-runner.ts`](workspace/workspace-review-runner.ts.md) | `bun workspace-review-runner.ts &lt;workspace id>`: the detached runner of one workspace review (`workspace-review.ts`… |
| [`workspace-review.ts`](workspace/workspace-review.ts.md)               | `workspaces.review`: the factory reviewer judges a workspace's diff against its base, as a detached job (contract… |
| [`workspace-sync.ts`](workspace/workspace-sync.ts.md)                   | Brings the target's green tip into a workspace's worktree (contract `workspaces`, section Sync of… |
| [`workspace-turns.ts`](workspace/workspace-turns.ts.md)                 | Who works in a workspace right now, so that a sync never changes files under a running tool. |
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
- [`packages/agent-factory/src/pi/`](pi.md)
- [`packages/agent-factory/src/views/`](views.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`workspaceView`](workspace/workspaces.ts.md#interface-workspaceView) | function | ×3 | ×10 | The published view: `base` and `behind` from git, `cost` the sum of `costs`, `repo` the primary checkout as… | `packages/agent-factory/src/workspace/workspaces.ts:125-129` |
| [`findWorkspace`](workspace/workspaces.ts.md#interface-findWorkspace) | function | ×2 | ×6 | By id or a unique prefix; `not_found` else. | `packages/agent-factory/src/workspace/workspaces.ts:95-97` |
| [`listWorkspaces`](workspace/workspaces.ts.md#interface-listWorkspaces) | function | ×2 | ×2 | The workspaces that hold a worktree, oldest first; `repo` a primary checkout. | `packages/agent-factory/src/workspace/workspaces.ts:100-105` |
| [`resumeWorkspaceJob`](workspace/workspace-land.ts.md#interface-resumeWorkspaceJob) | function | ×2 | ×3 | Starts the interrupted job of a `landing` or `reviewing` record again; nothing for any other, nor for a sandbox. | `packages/agent-factory/src/workspace/workspace-land.ts:97-101` |
| [`WorkspaceRecord`](workspace/workspaces.ts.md#interface-WorkspaceRecord) | interface | ×1 | ×1 |  | `packages/agent-factory/src/workspace/workspaces.ts:34-60` |
| [`announceSession`](workspace/workspace-turns.ts.md#interface-announceSession) | function | ×1 | ×2 | From now on the sessions working in the workspace announce their turns. | `packages/agent-factory/src/workspace/workspace-turns.ts:24-26` |
| [`beginTurn`](workspace/workspace-turns.ts.md#interface-beginTurn) | function | ×1 | ×1 | Marks `session`'s turn as running, once no sync runs. | `packages/agent-factory/src/workspace/workspace-turns.ts:29-34` |
| [`catchUp`](workspace/workspace-sync.ts.md#interface-catchUp) | function | ×1 | ×1 | Starts the sync of a workspace that came to rest behind its target: a move while it was busy passed it by. | `packages/agent-factory/src/workspace/workspace-sync.ts:59-62` |
| [`endTurn`](workspace/workspace-turns.ts.md#interface-endTurn) | function | ×1 | ×1 |  | `packages/agent-factory/src/workspace/workspace-turns.ts:36-38` |
| [`openWorkspace`](workspace/workspaces.ts.md#interface-openWorkspace) | function | ×1 | ×1 | A new workspace in state `open`; `repo` a primary checkout registered with `repos.add`, `target` the branch it forks… | `packages/agent-factory/src/workspace/workspaces.ts:194-233` |
| [`releaseWorkspace`](workspace/workspaces.ts.md#interface-releaseWorkspace) | function | ×1 | ×1 | Frees the workspace's slot; its open work committed onto its branch first unless it landed. The branch stays while it… | `packages/agent-factory/src/workspace/workspaces.ts:239-249` |
| [`renameWorkspaceBranch`](workspace/workspaces.ts.md#interface-renameWorkspaceBranch) | function | ×1 | ×1 | Renames the workspace's branch (`git branch -m`: its worktree follows). Refused while it lands or is reviewed (both… | `packages/agent-factory/src/workspace/workspaces.ts:255-270` |
| [`startLand`](workspace/workspace-land.ts.md#interface-startLand) | function | ×1 | ×1 | Puts the workspace in state `landing` at once and starts its land job. | `packages/agent-factory/src/workspace/workspace-land.ts:60-83` |
| [`startReview`](workspace/workspace-review.ts.md#interface-startReview) | function | ×1 | ×1 | Puts the workspace in state `reviewing` with its review running at once and starts the review job; a blank `brief`… | `packages/agent-factory/src/workspace/workspace-review.ts:42-71` |
| [`storeCommitMessage`](workspace/workspaces.ts.md#interface-storeCommitMessage) | function | ×1 | ×1 | Stores the message the workspace's landing commits, replacing an earlier one. Refused while it lands and once it ended. | `packages/agent-factory/src/workspace/workspaces.ts:273-282` |
| [`syncAtStep`](workspace/workspace-sync.ts.md#interface-syncAtStep) | function | ×1 | ×1 | The sync between two steps of `session`'s running turn; what its agent must read of it, null when nothing. Left alone… | `packages/agent-factory/src/workspace/workspace-sync.ts:77-91` |
| [`syncWorkspace`](workspace/workspace-sync.ts.md#interface-syncWorkspace) | function | ×1 | ×1 |  | `packages/agent-factory/src/workspace/workspace-sync.ts:42-50` |
| [`updateWorkspace`](workspace/workspaces.ts.md#interface-updateWorkspace) | function | ×1 | ×1 | `change` applied to the record `id` (exact) under its lock, and written. | `packages/agent-factory/src/workspace/workspaces.ts:120-122` |
| [`workspaceOfRoot`](workspace/workspace-turns.ts.md#interface-workspaceOfRoot) | function | ×1 | ×2 | The workspace whose worktree is `root`; undefined when it is none. | `packages/agent-factory/src/workspace/workspace-turns.ts:19-21` |
| [`workspaceTargets`](workspace/workspaces.ts.md#interface-workspaceTargets) | function | ×1 | ×1 | The local branches of `repo` that hold a `factory.yaml`, the last committed first, without those a pi-slot has checked… | `packages/agent-factory/src/workspace/workspaces.ts:167-176` |

**`workspaceView`** · `packages/agent-factory/src/workspace/workspaces.ts:125-129` · function · ×3 files · ×10 uses

```ts
export async function workspaceView(record: WorkspaceRecord): Promise<WorkspaceView>
```

The published view: `base` and `behind` from git, `cost` the sum of `costs`, `repo` the primary checkout as `repos.list` names it.

**`findWorkspace`** · `packages/agent-factory/src/workspace/workspaces.ts:95-97` · function · ×2 files · ×6 uses

```ts
export async function findWorkspace(id: string): Promise<WorkspaceRecord>
```

By id or a unique prefix; `not_found` else.

**`listWorkspaces`** · `packages/agent-factory/src/workspace/workspaces.ts:100-105` · function · ×2 files · ×2 uses

```ts
export async function listWorkspaces(filter: { repo?: string; owner?: string } = {}): Promise<WorkspaceRecord[]>
```

The workspaces that hold a worktree, oldest first; `repo` a primary checkout.

**`resumeWorkspaceJob`** · `packages/agent-factory/src/workspace/workspace-land.ts:97-101` · function · ×2 files · ×3 uses

```ts
export async function resumeWorkspaceJob(record: WorkspaceRecord, env: RunnerEnv): Promise<void>
```

Starts the interrupted job of a `landing` or `reviewing` record again; nothing for any other, nor for a sandbox.

**`WorkspaceRecord`** · `packages/agent-factory/src/workspace/workspaces.ts:34-60` · interface · ×1 files · ×1 uses

```ts
export interface WorkspaceRecord
```

**`announceSession`** · `packages/agent-factory/src/workspace/workspace-turns.ts:24-26` · function · ×1 files · ×2 uses

```ts
export async function announceSession(record: WorkspaceRecord): Promise<void>
```

From now on the sessions working in the workspace announce their turns.

**`beginTurn`** · `packages/agent-factory/src/workspace/workspace-turns.ts:29-34` · function · ×1 files · ×1 uses

```ts
export async function beginTurn(id: string, session: string): Promise<void>
```

Marks `session`'s turn as running, once no sync runs.

**`catchUp`** · `packages/agent-factory/src/workspace/workspace-sync.ts:59-62` · function · ×1 files · ×1 uses

```ts
export async function catchUp(id: string, env: RunnerEnv): Promise<void>
```

Starts the sync of a workspace that came to rest behind its target: a move while it was busy passed it by.

**`endTurn`** · `packages/agent-factory/src/workspace/workspace-turns.ts:36-38` · function · ×1 files · ×1 uses

```ts
export async function endTurn(id: string, session: string): Promise<void>
```

**`openWorkspace`** · `packages/agent-factory/src/workspace/workspaces.ts:194-233` · function · ×1 files · ×1 uses

```ts
export async function openWorkspace(input: { repo: string; title: string; owner?: string; target?: string }): Promise<WorkspaceRecord>
```

A new workspace in state `open`; `repo` a primary checkout registered with `repos.add`, `target` the branch it forks from and lands on.

**`releaseWorkspace`** · `packages/agent-factory/src/workspace/workspaces.ts:239-249` · function · ×1 files · ×1 uses

```ts
export async function releaseWorkspace(id: string): Promise<WorkspaceRecord>
```

Frees the workspace's slot; its open work committed onto its branch first unless it landed. The branch stays while
it holds commits its target lacks. Idempotent; refused while it lands. Under the record's lock: no land starts meanwhile.

**`renameWorkspaceBranch`** · `packages/agent-factory/src/workspace/workspaces.ts:255-270` · function · ×1 files · ×1 uses

```ts
export async function renameWorkspaceBranch(id: string, branch: string): Promise<WorkspaceRecord>
```

Renames the workspace's branch (`git branch -m`: its worktree follows). Refused while it lands or is reviewed (both
jobs read the branch), once it ended, for a name git refuses and for a branch that exists. Under the record's lock.

**`startLand`** · `packages/agent-factory/src/workspace/workspace-land.ts:60-83` · function · ×1 files · ×1 uses

```ts
export async function startLand(id: string, env: RunnerEnv, { skipsGates = false } = {}): Promise<WorkspaceRecord>
```

Puts the workspace in state `landing` at once and starts its land job.

**`startReview`** · `packages/agent-factory/src/workspace/workspace-review.ts:42-71` · function · ×1 files · ×1 uses

```ts
export async function startReview(id: string, brief: string | undefined, env: RunnerEnv): Promise<WorkspaceRecord>
```

Puts the workspace in state `reviewing` with its review running at once and starts the review job; a blank `brief` counts as none.

**`storeCommitMessage`** · `packages/agent-factory/src/workspace/workspaces.ts:273-282` · function · ×1 files · ×1 uses

```ts
export async function storeCommitMessage(id: string, message: string): Promise<WorkspaceRecord>
```

Stores the message the workspace's landing commits, replacing an earlier one. Refused while it lands and once it ended.

**`syncAtStep`** · `packages/agent-factory/src/workspace/workspace-sync.ts:77-91` · function · ×1 files · ×1 uses

```ts
export async function syncAtStep(id: string, session: string, env: RunnerEnv): Promise<StepSync | null>
```

The sync between two steps of `session`'s running turn; what its agent must read of it, null when nothing. Left alone
while another session of the same worktree is in a turn (its tool may run) and while the index holds staged changes:
a sync resets it, and the agent's next step may commit them.

**`syncWorkspace`** · `packages/agent-factory/src/workspace/workspace-sync.ts:42-50` · function · ×1 files · ×1 uses

```ts
export async function syncWorkspace(id: string, env: RunnerEnv): Promise<WorkspaceSync>
```

**`updateWorkspace`** · `packages/agent-factory/src/workspace/workspaces.ts:120-122` · function · ×1 files · ×1 uses

```ts
export function updateWorkspace(id: string, change: (record: WorkspaceRecord) => WorkspaceRecord): Promise<WorkspaceRecord>
```

`change` applied to the record `id` (exact) under its lock, and written.

**`workspaceOfRoot`** · `packages/agent-factory/src/workspace/workspace-turns.ts:19-21` · function · ×1 files · ×2 uses

```ts
export async function workspaceOfRoot(root: string): Promise<WorkspaceRecord | undefined>
```

The workspace whose worktree is `root`; undefined when it is none.

**`workspaceTargets`** · `packages/agent-factory/src/workspace/workspaces.ts:167-176` · function · ×1 files · ×1 uses

```ts
export async function workspaceTargets(repo: string): Promise<WorkspaceTargets>
```

The local branches of `repo` that hold a `factory.yaml`, the last committed first, without those a pi-slot has checked
out: they belong to a running task or workspace. `current` is the primary checkout's branch, else the default branch.
