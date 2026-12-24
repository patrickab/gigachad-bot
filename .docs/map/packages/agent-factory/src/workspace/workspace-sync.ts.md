# `packages/agent-factory/src/workspace/workspace-sync.ts`

Brings the target's green tip into a workspace's worktree (contract `workspaces`, section Sync of…

## Directory

- [`packages/agent-factory/src/workspace/`](../workspace.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](../base/spawn.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/sync-facts.ts`](../plan/sync-facts.ts.md)
- [`packages/agent-factory/src/pool/pi-slots-folder.ts`](../pool/pi-slots-folder.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/target-moved.ts`](../task/target-moved.ts.md)
- [`packages/agent-factory/src/task/worktree-sync.ts`](../task/worktree-sync.ts.md)
- [`packages/agent-factory/src/workspace/workspace-turns.ts`](workspace-turns.ts.md)
- [`packages/agent-factory/src/workspace/workspaces.ts`](workspaces.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-workspaces.ts`](../actions/actions-workspaces.ts.md)
- [`packages/agent-factory/src/pi/workspace-session.ts`](../pi/workspace-session.ts.md)
- [`packages/agent-factory/src/workspace/sync-dependents.ts`](sync-dependents.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review-runner.ts`](workspace-review-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`catchUp`](#interface-catchUp) | function | ×2 | ×2 | Starts the sync of a workspace that came to rest behind its target: a move while it was busy passed it by. | `packages/agent-factory/src/workspace/workspace-sync.ts:59-62` |
| [`syncAtStep`](#interface-syncAtStep) | function | ×1 | ×1 | The sync between two steps of `session`'s running turn; what its agent must read of it, null when nothing. Left alone… | `packages/agent-factory/src/workspace/workspace-sync.ts:77-91` |
| [`syncRestingWorkspace`](#interface-syncRestingWorkspace) | function | ×1 | ×1 | Syncs a workspace whose agents all rest (`workspace-turns.ts`) and that lacks commits of its target; any other is left… | `packages/agent-factory/src/workspace/workspace-sync.ts:65-70` |
| [`syncWorkspace`](#interface-syncWorkspace) | function | ×1 | ×1 |  | `packages/agent-factory/src/workspace/workspace-sync.ts:42-50` |
| [`StepSync`](#interface-StepSync) | interface | ×0 | ×0 | What a sync between two steps tells the agent; a conflict must be resolved, the rest is for information. | `packages/agent-factory/src/workspace/workspace-sync.ts:37-40` |

<a id="interface-catchUp"></a>

**`catchUp`** · `packages/agent-factory/src/workspace/workspace-sync.ts:59-62` · function · ×2 files · ×2 uses

```ts
export async function catchUp(id: string, env: RunnerEnv): Promise<void>
```

Starts the sync of a workspace that came to rest behind its target: a move while it was busy passed it by.

<a id="interface-syncAtStep"></a>

**`syncAtStep`** · `packages/agent-factory/src/workspace/workspace-sync.ts:77-91` · function · ×1 files · ×1 uses

```ts
export async function syncAtStep(id: string, session: string, env: RunnerEnv): Promise<StepSync | null>
```

The sync between two steps of `session`'s running turn; what its agent must read of it, null when nothing. Left alone
while another session of the same worktree is in a turn (its tool may run) and while the index holds staged changes:
a sync resets it, and the agent's next step may commit them.

<a id="interface-syncRestingWorkspace"></a>

**`syncRestingWorkspace`** · `packages/agent-factory/src/workspace/workspace-sync.ts:65-70` · function · ×1 files · ×1 uses

```ts
export async function syncRestingWorkspace(id: string, env: RunnerEnv): Promise<void>
```

Syncs a workspace whose agents all rest (`workspace-turns.ts`) and that lacks commits of its target; any other is left alone.

<a id="interface-syncWorkspace"></a>

**`syncWorkspace`** · `packages/agent-factory/src/workspace/workspace-sync.ts:42-50` · function · ×1 files · ×1 uses

```ts
export async function syncWorkspace(id: string, env: RunnerEnv): Promise<WorkspaceSync>
```

<a id="interface-StepSync"></a>

**`StepSync`** · `packages/agent-factory/src/workspace/workspace-sync.ts:37-40` · interface · ×0 files · ×0 uses

```ts
export interface StepSync
```

What a sync between two steps tells the agent; a conflict must be resolved, the rest is for information.
