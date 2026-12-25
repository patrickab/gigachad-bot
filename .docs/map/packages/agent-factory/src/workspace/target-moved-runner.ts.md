# `packages/agent-factory/src/workspace/target-moved-runner.ts`

Background process started when a target branch moved; syncs the plans, waves and workspaces that land on it.
Entry: Detached process that syncs the dependents of a moved target branch

Syncing the dependents can take long, so the factory starts this process and goes on: after a landing, a passed proof or a reported move, when a wave's runner sees a move, or when a workspace comes to rest behind its target. It holds the one list of all kinds of branches and hands it to the shared sync run.

Consumes:
- Command-line arguments: the repository path, the target branch and, optionally, the session told of the end of a proof the run starts

Provides:
- A serialized sync per repository and target; an error outside the single syncs is written to stderr with exit code 1, a failing sync of a plan, wave or workspace is only logged
- Its run as a function, with which tests bring a moved target to all kinds in their own process

Invariants:
- Runs of one repository and target wait for each other without a timeout, so the last run always sees the last tip
- The list of kinds is made anew for each run: plans and waves share one reading of the repository's waves, which a later run must not reuse

State:
- One lock file per repository and target under `target-syncs/` in the factory home

## Directory

- [`packages/agent-factory/src/workspace/`](../workspace.md)

## Imports

- [`packages/agent-factory/src/base/engine.ts`](../base/engine.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/central/central.ts`](../central/central.ts.md)
- [`packages/agent-factory/src/plan/sync-facts.ts`](../plan/sync-facts.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-sync.ts`](../wave/wave-sync.ts.md)
- [`packages/agent-factory/src/workspace/workspace-sync.ts`](workspace-sync.ts.md)

## Imported by

- [`packages/agent-factory/src/workspace/runner-test-kit.ts`](runner-test-kit.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`syncMovedTarget`](#interface-syncMovedTarget) | function | ×1 | ×1 | Brings what lands on `target` of `repo` up to it, after the runs of the same target before it. | `packages/agent-factory/src/workspace/target-moved-runner.ts:27-32` |

<a id="interface-syncMovedTarget"></a>

**`syncMovedTarget`** · `packages/agent-factory/src/workspace/target-moved-runner.ts:27-32` · function · ×1 files · ×1 uses

```ts
export async function syncMovedTarget(repo: string, target: string, origin: string | null = null): Promise<void>
```

Brings what lands on `target` of `repo` up to it, after the runs of the same target before it.
