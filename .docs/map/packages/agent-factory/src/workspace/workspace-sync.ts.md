# `packages/agent-factory/src/workspace/workspace-sync.ts`

`workspaces.sync`: brings the target's green tip into a workspace's worktree at its agent's turn boundary (contract…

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
- [`packages/agent-factory/src/task/worktree-sync.ts`](../task/worktree-sync.ts.md)
- [`packages/agent-factory/src/workspace/workspaces.ts`](workspaces.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-workspaces.ts`](../actions/actions-workspaces.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`syncWorkspace`](#interface-syncWorkspace) | function | ×1 | ×1 |  | `packages/agent-factory/src/workspace/workspace-sync.ts:26-45` |

<a id="interface-syncWorkspace"></a>

**`syncWorkspace`** · `packages/agent-factory/src/workspace/workspace-sync.ts:26-45` · function · ×1 files · ×1 uses

```ts
export async function syncWorkspace(id: string, env: RunnerEnv): Promise<WorkspaceSync>
```
