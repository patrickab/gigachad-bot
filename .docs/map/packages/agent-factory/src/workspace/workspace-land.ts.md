# `packages/agent-factory/src/workspace/workspace-land.ts`

`workspaces.land`: lands a workspace's work on its target as a detached job (`landJob`, runner…

## Directory

- [`packages/agent-factory/src/workspace/`](../workspace.md)

## Imports

- [`packages/agent-factory/src/agents/role-child.ts`](../agents/role-child.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/config.ts`](../base/config.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/job.ts`](../base/job.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](../base/spawn.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/commit-writer.ts`](../task/commit-writer.ts.md)
- [`packages/agent-factory/src/task/commitmsg.ts`](../task/commitmsg.ts.md)
- [`packages/agent-factory/src/task/gates.ts`](../task/gates.ts.md)
- [`packages/agent-factory/src/task/land-hook.ts`](../task/land-hook.ts.md)
- [`packages/agent-factory/src/task/merge.ts`](../task/merge.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review.ts`](workspace-review.ts.md)
- [`packages/agent-factory/src/workspace/workspaces.ts`](workspaces.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-tasks.ts`](../actions/actions-tasks.ts.md)
- [`packages/agent-factory/src/actions/actions-workspaces.ts`](../actions/actions-workspaces.ts.md)
- [`packages/agent-factory/src/workspace/workspace-land-runner.ts`](workspace-land-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`resumeWorkspaceJob`](#interface-resumeWorkspaceJob) | function | ×2 | ×3 | Starts the interrupted job of a `landing` or `reviewing` record again; nothing for any other, nor for a sandbox. | `packages/agent-factory/src/workspace/workspace-land.ts:97-101` |
| [`landJob`](#interface-landJob) | constant | ×1 | ×1 |  | `packages/agent-factory/src/workspace/workspace-land.ts:49-57` |
| [`landWorkspace`](#interface-landWorkspace) | function | ×1 | ×1 | The land job's work (its runner calls it): lands the `landing` workspace `id` or records why not. | `packages/agent-factory/src/workspace/workspace-land.ts:110-130` |
| [`startLand`](#interface-startLand) | function | ×1 | ×1 | Puts the workspace in state `landing` at once and starts its land job. | `packages/agent-factory/src/workspace/workspace-land.ts:60-83` |
| [`recordLandIntent`](#interface-recordLandIntent) | function | ×0 | ×0 | Records the intent of the land's merge right before the target moves; the resume reads it. | `packages/agent-factory/src/workspace/workspace-land.ts:104-107` |

<a id="interface-resumeWorkspaceJob"></a>

**`resumeWorkspaceJob`** · `packages/agent-factory/src/workspace/workspace-land.ts:97-101` · function · ×2 files · ×3 uses

```ts
export async function resumeWorkspaceJob(record: WorkspaceRecord, env: RunnerEnv): Promise<void>
```

Starts the interrupted job of a `landing` or `reviewing` record again; nothing for any other, nor for a sandbox.

<a id="interface-landJob"></a>

**`landJob`** · `packages/agent-factory/src/workspace/workspace-land.ts:49-57` · constant · ×1 files · ×1 uses

```ts
export const landJob: JobKind<WorkspaceRecord>
```

<a id="interface-landWorkspace"></a>

**`landWorkspace`** · `packages/agent-factory/src/workspace/workspace-land.ts:110-130` · function · ×1 files · ×1 uses

```ts
export async function landWorkspace(id: string, env: RunnerEnv): Promise<void>
```

The land job's work (its runner calls it): lands the `landing` workspace `id` or records why not.

<a id="interface-startLand"></a>

**`startLand`** · `packages/agent-factory/src/workspace/workspace-land.ts:60-83` · function · ×1 files · ×1 uses

```ts
export async function startLand(id: string, env: RunnerEnv, { skipsGates = false } = {}): Promise<WorkspaceRecord>
```

Puts the workspace in state `landing` at once and starts its land job.

<a id="interface-recordLandIntent"></a>

**`recordLandIntent`** · `packages/agent-factory/src/workspace/workspace-land.ts:104-107` · function · ×0 files · ×0 uses

```ts
export async function recordLandIntent(id: string, intent: MergeIntentData): Promise<void>
```

Records the intent of the land's merge right before the target moves; the resume reads it.
