# `packages/agent-factory/src/workspace/workspace-full-run.ts`

Runs the repository's full checks after a workspace landed and starts a repair task when they fail.

A landing waits at most for the quicker blocking checks; the complete ones (`merge_gates`) run afterwards on the landed commit. This file wraps the landing, follows that run to its end and stores the result in the workspace's record. When a check fails on the default branch, it starts one standalone factory task that repairs the branch, unless an earlier repair task is still unfinished.

Consumes:
- `merge_gates` of the landed commit's factory configuration; without any there is no full run and the dependents are synced directly
- The shared gate proof of a commit: a proof another caller already started is followed instead of starting a second one

Provides:
- The `fullRun` part of the workspace record: running, passed, failed (with the failing step and repair task) or error

Invariants:
- The record says `running` before the landing starts, so no reader sees a landed workspace without its run
- The full-run lock is held from before the landing to the end of the run: `running` without that lock is read as an interrupted run
- The full run never changes or undoes the landing
- At most one unfinished repair task per repository: the look for one and the start of a new one happen under one repository-wide lock

State:
- The result lives in the workspace record; repair tasks are recognised by the tag `full-run` and by belonging to no wave

Facts:
- The full run is followed even when the landing threw: a release that failed after the merge still leaves the workspace landed
- No repair task for a target other than the default branch: its merge would push that branch, which a workspace landing never does
- A failure caused by the environment is recorded as `error` and starts no repair task
- A repair task that fails to start is only logged; the record then shows the failure without a task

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

- [`packages/agent-factory/src/workspace/runner-test-kit.ts`](runner-test-kit.ts.md)
- [`packages/agent-factory/src/workspace/workspace-land-runner.ts`](workspace-land-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`landWithFullRun`](#interface-landWithFullRun) | function | ×2 | ×2 | Runs `land` for the `landing` workspace `id`, then the full run of what it landed, to its end. | `packages/agent-factory/src/workspace/workspace-full-run.ts:35-46` |
| [`FIX_TASK_TAG`](#interface-FIX_TASK_TAG) | constant | ×0 | ×0 |  | `packages/agent-factory/src/workspace/workspace-full-run.ts:31` |

<a id="interface-landWithFullRun"></a>

**`landWithFullRun`** · `packages/agent-factory/src/workspace/workspace-full-run.ts:35-46` · function · ×2 files · ×2 uses

```ts
export async function landWithFullRun(id: string, land: () => Promise<void>, env: RunnerEnv): Promise<void>
```

Runs `land` for the `landing` workspace `id`, then the full run of what it landed, to its end.

<a id="interface-FIX_TASK_TAG"></a>

**`FIX_TASK_TAG`** · `packages/agent-factory/src/workspace/workspace-full-run.ts:31` · constant · ×0 files · ×0 uses

```ts
export const FIX_TASK_TAG
```
