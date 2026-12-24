# `packages/agent-factory/src/workspace/sync-dependents.ts`

Brings every plan, wave and workspace that lands on a branch up to that branch after it moved.

When a target branch gains commits, the work based on it would drift until it conflicts at its own landing. This step runs in a detached process after such a move: it first syncs the plans and waves on the branch, then each workspace (an outside agent's long-lived worktree) whose agent rests. Tasks and workspaces in a running turn are not handled here; they sync themselves at their next turn or step boundary.

Consumes:
- The target's green state: only a tip whose gates are proven is merged, and a missing proof is started, whose end triggers this pass again
- The workspace records of the repository, filtered by target branch

Provides:
- One pass that brings all dependents of a branch up to its green tip

Invariants:
- One failing plan sync or workspace sync is only logged and holds back no other worktree
- A target branch that no longer exists locally ends the pass without doing anything

Facts:
- Workspaces are synced one after another, not in parallel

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
