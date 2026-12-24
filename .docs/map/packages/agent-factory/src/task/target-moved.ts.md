# `packages/agent-factory/src/task/target-moved.ts`

Tells the factory that a branch moved or turned green: every worktree that lands on it is brought up to it.

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](../base/spawn.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-workspaces.ts`](../actions/actions-workspaces.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](../plan/plan-landing.ts.md)
- [`packages/agent-factory/src/task/ops.ts`](ops.ts.md)
- [`packages/agent-factory/src/wave/gates-prove.ts`](../wave/gates-prove.ts.md)
- [`packages/agent-factory/src/wave/wave-runner.ts`](../wave/wave-runner.ts.md)
- [`packages/agent-factory/src/workspace/workspace-full-run.ts`](../workspace/workspace-full-run.ts.md)
- [`packages/agent-factory/src/workspace/workspace-sync.ts`](../workspace/workspace-sync.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`pokeDependents`](#interface-pokeDependents) | function | ×7 | ×8 | Starts the sync of what lands on `target` of the repository `cwd` lies in; a failure is only logged. | `packages/agent-factory/src/task/target-moved.ts:20-32` |

<a id="interface-pokeDependents"></a>

**`pokeDependents`** · `packages/agent-factory/src/task/target-moved.ts:20-32` · function · ×7 files · ×8 uses

```ts
export async function pokeDependents(cwd: string, target: string, env: RunnerEnv = process.env): Promise<void>
```

Starts the sync of what lands on `target` of the repository `cwd` lies in; a failure is only logged.
