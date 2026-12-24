# `packages/agent-factory/src/workspace/sync-dependents.ts`

Every worktree is kept up to the branch it lands on, whichever branch that is (contract target-sync): once a branch…

## Directory

- [`packages/agent-factory/src/workspace/`](../workspace.md)

## Imports

- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](../base/spawn.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/target-sync.ts`](../plan/target-sync.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/workspace/workspace-sync.ts`](workspace-sync.ts.md)
- [`packages/agent-factory/src/workspace/workspaces.ts`](workspaces.ts.md)

## Imported by

- [`packages/agent-factory/src/workspace/target-moved-runner.ts`](target-moved-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`syncDependents`](#interface-syncDependents) | function | ×1 | ×1 | Brings what lands on `target` up to its green tip; one worktree that fails is logged and holds back no other. | `packages/agent-factory/src/workspace/sync-dependents.ts:18-25` |

<a id="interface-syncDependents"></a>

**`syncDependents`** · `packages/agent-factory/src/workspace/sync-dependents.ts:18-25` · function · ×1 files · ×1 uses

```ts
export async function syncDependents(repo: string, target: string, env: RunnerEnv): Promise<void>
```

Brings what lands on `target` up to its green tip; one worktree that fails is logged and holds back no other.
