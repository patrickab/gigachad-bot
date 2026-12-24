# `packages/agent-factory/src/workspace/workspace-full-run.ts`

The full run after a landing (contract `workspace-full-run`): `merge_gates` on the landed commit as a gate proof, and…

## Directory

- [`packages/agent-factory/src/workspace/`](../workspace.md)

## Imports

- [`packages/agent-factory/src/base/config.ts`](../base/config.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](../base/spawn.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/session-inbox.ts`](../task/session-inbox.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/task/target-moved.ts`](../task/target-moved.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/wave/gates-prove.ts`](../wave/gates-prove.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](../wave/wave-task-steps.ts.md)
- [`packages/agent-factory/src/workspace/workspaces.ts`](workspaces.ts.md)

## Imported by

- [`packages/agent-factory/src/workspace/workspace-land-runner.ts`](workspace-land-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`landWithFullRun`](#interface-landWithFullRun) | function | ×1 | ×1 | Runs `land` for the `landing` workspace `id`, then the full run of what it landed, to its end. | `packages/agent-factory/src/workspace/workspace-full-run.ts:35-46` |
| [`FIX_TASK_TAG`](#interface-FIX_TASK_TAG) | constant | ×0 | ×0 |  | `packages/agent-factory/src/workspace/workspace-full-run.ts:31` |

<a id="interface-landWithFullRun"></a>

**`landWithFullRun`** · `packages/agent-factory/src/workspace/workspace-full-run.ts:35-46` · function · ×1 files · ×1 uses

```ts
export async function landWithFullRun(id: string, land: () => Promise<void>, env: RunnerEnv): Promise<void>
```

Runs `land` for the `landing` workspace `id`, then the full run of what it landed, to its end.

<a id="interface-FIX_TASK_TAG"></a>

**`FIX_TASK_TAG`** · `packages/agent-factory/src/workspace/workspace-full-run.ts:31` · constant · ×0 files · ×0 uses

```ts
export const FIX_TASK_TAG
```
