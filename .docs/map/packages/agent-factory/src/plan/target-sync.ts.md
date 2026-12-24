# `packages/agent-factory/src/plan/target-sync.ts`

Keeps plan and wave branches up to date with the branch they came from, and tells a wave when that affects its tasks.

Work on a branch that falls behind its target meets its conflicts late. Wave runners and target moves call this step, which merges the target into the open plans' central branches and those into the waves still building. A wave's orchestrator hears of it only when the move changes files its unmerged tasks touch or import.

Consumes:
- The gate state of the target's tip
- The open plans and building waves of the repository, from their records
- The one branch sync in `plan-store.ts`

Provides:
- Up-to-date plan and wave branches below a target
- One sync record per new wave branch tip, with a message when a task is affected; only then is the wave's runner poked

Invariants:
- Only the target is gated: plan and wave branches are merged ungated, also when an agent moved a central branch by hand to resolve a conflict
- A wave whose review has begun takes no merge
- One sync per repository and target at a time; a second caller returns at once instead of waiting

State:
- The lock `factory-sync-<target>.lock` in the repository's git directory
- Sync records in the wave's store; the last one's commit is where the next comparison starts

Facts:
- A conflict skips the branch without telling anyone: its landing handles it later
- With a target that is not green, plan branches still flow into their waves; only the target's own commits wait
- Open plans are found through the repository's waves: a plan without a wave is not synced
- A wave tip moved by a merged task is recorded too, not only one moved by a merge from the source
- A task that has not started is judged by its declared files alone; a declared directory covers the changed files below it

## Directory

- [`packages/agent-factory/src/plan/`](../plan.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](../base/spawn.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/plan-state.ts`](plan-state.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](plan-store.ts.md)
- [`packages/agent-factory/src/plan/sync-facts.ts`](sync-facts.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](../task/task-views.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](../wave/wave-views.ts.md)

## Imported by

- [`packages/agent-factory/src/wave/wave-runner.ts`](../wave/wave-runner.ts.md)
- [`packages/agent-factory/src/workspace/sync-dependents.ts`](../workspace/sync-dependents.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`syncTarget`](#interface-syncTarget) | function | ×2 | ×2 | Brings every branch of `repo` forked from `target` up to date, recursively: the green target tip into open plan… | `packages/agent-factory/src/plan/target-sync.ts:39-55` |

<a id="interface-syncTarget"></a>

**`syncTarget`** · `packages/agent-factory/src/plan/target-sync.ts:39-55` · function · ×2 files · ×2 uses

```ts
export async function syncTarget(repo: string, target: string, fallbackOrigin: string | null, env: RunnerEnv): Promise<void>
```

Brings every branch of `repo` forked from `target` up to date, recursively: the green target tip into open plan
centrals on it; each central's (or the target's) tip into its orchestrating/building waves (review not begun);
records a WaveSync for each new wave branch tip. Non-blocking per (repo, target): a held lock skips.
