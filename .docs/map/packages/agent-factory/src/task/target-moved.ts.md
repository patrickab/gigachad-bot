# `packages/agent-factory/src/task/target-moved.ts`

Starts the background sync of open worktrees after the branch they land on moved or turned green.

Agents outside the factory work in long-lived workspaces that later land on a target branch. When a factory landing, a passed proof or the action `workspaces.targetMoved` reports a move of that branch, or a workspace comes to rest behind it, this starts a separate process that merges the branch's green tip into the workspaces whose agents announce their turns and rest.

Consumes:
- Workspace records under `<factoryHome>/workspaces`, read as plain JSON
- `bun` on the PATH, to run the workspace area's sync script

Provides:
- A fire-and-forget trigger: any failure is logged and never reaches the caller

Invariants:
- After a factory landing, call it only once the new commit is recorded as mergeable, else the sync proves that commit again; a commit made outside the factory gets its proof through this call

State:
- The started process logs to `<factoryHome>/target-syncs/runner.log`

Facts:
- The sync runs in its own process because it needs code of higher areas that this directory may not import
- Nothing starts when the repository has no workspace in state `open` or `conflict`; waves and tasks sync from their own runners
- The record fields `repo` and `state` are read without the owning module, so a change of the workspace record format must be made here too
- One unreadable workspace record makes the whole trigger fail with only a log line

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
