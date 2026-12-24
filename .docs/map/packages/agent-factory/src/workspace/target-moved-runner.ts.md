# `packages/agent-factory/src/workspace/target-moved-runner.ts`

Background process started when a target branch moved; syncs the plans, waves and workspaces that land on it.
Entry: Detached process that syncs the dependents of a moved target branch

Syncing the dependents can take long, so the factory starts this process and goes on: after a landing, a passed proof or a reported move, or when a workspace comes to rest behind its target. Without an open or conflicting workspace in the repository it starts none. It takes a repository and a branch name and hands them to the pass that syncs plans, waves and workspaces.

Consumes:
- Two command-line arguments: the repository path and the target branch

Provides:
- A serialized sync per repository and target; an error outside the single syncs is written to stderr with exit code 1, a failing sync of a plan, wave or workspace is only logged

Invariants:
- Runs of one repository and target wait for each other without a timeout, so the last run always sees the last tip

State:
- One lock file per repository and target under `target-syncs/` in the factory home

## Directory

- [`packages/agent-factory/src/workspace/`](../workspace.md)

## Imports

- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/workspace/sync-dependents.ts`](sync-dependents.ts.md)

## Imported by

- [`packages/agent-factory/src/workspace/runner-test-kit.ts`](runner-test-kit.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`syncMovedTarget`](#interface-syncMovedTarget) | function | ×1 | ×1 | Brings what lands on `target` of `repo` up to it, after the runs of the same target before it. | `packages/agent-factory/src/workspace/target-moved-runner.ts:13-18` |

<a id="interface-syncMovedTarget"></a>

**`syncMovedTarget`** · `packages/agent-factory/src/workspace/target-moved-runner.ts:13-18` · function · ×1 files · ×1 uses

```ts
export async function syncMovedTarget(repo: string, target: string): Promise<void>
```

Brings what lands on `target` of `repo` up to it, after the runs of the same target before it.
