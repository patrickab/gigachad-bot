# `packages/agent-factory/src/plan/target-sync.ts`

Keeps every branch the factory forked below a repository's target up to date with its source, recursively and without a…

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
