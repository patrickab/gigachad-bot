# `packages/agent-factory/src/base/lock.ts`

Pid locks of the factory's background runners and the one way such a runner is started.

A lock file marks a task, wave or job as being worked on and names the process doing it. The starter takes the lock and passes it to the runner it spawns, so no second runner can start as long as the starter lives until the handover. Every start here also tries to start the machine sampler, the process that records how busy the machine is while the factory works.

Consumes:
- memory-store's lock helpers, re-exported here
- `/proc` for process start times and command lines
- `bun` on PATH
- The start of the machine sampler, which does nothing while one runs

Provides:
- Start of a detached runner that owns the lock afterwards; on failure the lock is released and the error thrown
- A runner started from inside a booked command inherits nothing of that booking, so it books cores for its own commands
- The rule whether a runner is alive: the locked pid runs with the runner's id among its arguments

Invariants:
- The caller holds the lock before it starts a runner
- Only the process that holds a lock can hand it over
- The sampler's start is never awaited: it must not delay or fail the runner's
- A runner that stays up without work of its own is started with `isStanding`; without it the machine sampler never ends while that runner lives

State:
- A lock file holds `<pid> <process start time>`; the start time tells a reused pid from the holder

Facts:
- This file and `machine-sampler.ts` import each other: neither may call the other while the modules load
- A lock whose holder is gone is stale and taken over by the next locker
- A held lock throws memory-store's `busy` error, not the factory's own error class
- Variables passed in `vars` are added after filtering, so they are the only way to give a runner the factory's private variables

## Directory

- [`packages/agent-factory/src/base/`](../base.md)

## Imports

- [`packages/agent-factory/src/base/control-group.ts`](control-group.ts.md)
- [`packages/agent-factory/src/base/machine-sampler.ts`](machine-sampler.ts.md)
- [`packages/agent-factory/src/base/run.ts`](run.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](spawn.ts.md)

## Imported by

- [`factory/preview_sample_plan.ts`](../../../../factory/preview_sample_plan.ts.md)
- [`packages/agent-factory/scripts/measure-looks.ts`](../../scripts/measure-looks.ts.md)
- [`packages/agent-factory/src/actions/actions-test-kit.ts`](../actions/actions-test-kit.ts.md)
- [`packages/agent-factory/src/actions/thread-supervisors.ts`](../actions/thread-supervisors.ts.md)
- [`packages/agent-factory/src/agents/agent-runs.ts`](../agents/agent-runs.ts.md)
- [`packages/agent-factory/src/agents/explainer-runner.ts`](../agents/explainer-runner.ts.md)
- [`packages/agent-factory/src/agents/explainers.ts`](../agents/explainers.ts.md)
- [`packages/agent-factory/src/agents/scout-runner.ts`](../agents/scout-runner.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](../agents/scouts.ts.md)
- [`packages/agent-factory/src/agents/tool-server-runner.ts`](../agents/tool-server-runner.ts.md)
- [`packages/agent-factory/src/agents/tool-server.ts`](../agents/tool-server.ts.md)
- [`packages/agent-factory/src/base/dependency-checkouts.ts`](dependency-checkouts.ts.md)
- [`packages/agent-factory/src/base/job.ts`](job.ts.md)
- [`packages/agent-factory/src/base/landed-commits.ts`](landed-commits.ts.md)
- [`packages/agent-factory/src/base/machine-sampler-runner.ts`](machine-sampler-runner.ts.md)
- [`packages/agent-factory/src/base/machine-sampler.ts`](machine-sampler.ts.md)
- [`packages/agent-factory/src/base/release-roots.ts`](release-roots.ts.md)
- [`packages/agent-factory/src/base/release-users.ts`](release-users.ts.md)
- [`packages/agent-factory/src/central-worktree/proof.ts`](../central-worktree/proof.ts.md)
- [`packages/agent-factory/src/central-worktree/sync.ts`](../central-worktree/sync.ts.md)
- [`packages/agent-factory/src/notify/notice-look.ts`](../notify/notice-look.ts.md)
- [`packages/agent-factory/src/notify/supervisor-inbox.ts`](../notify/supervisor-inbox.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](../pi/task-session.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](../plan/brainstorm.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](../plan/plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-due.ts`](../plan/plan-due.ts.md)
- [`packages/agent-factory/src/plan/plan-fix-waves.ts`](../plan/plan-fix-waves.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](../plan/plan-landing.ts.md)
- [`packages/agent-factory/src/pool/core-budget.ts`](../pool/core-budget.ts.md)
- [`packages/agent-factory/src/pool/pi-slots.ts`](../pool/pi-slots.ts.md)
- [`packages/agent-factory/src/release.ts`](../release.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/task/after-merge.ts`](../task/after-merge.ts.md)
- [`packages/agent-factory/src/task/core-test-kit.ts`](../task/core-test-kit.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/runner.ts`](../task/runner.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/wave/coder-delivery.ts`](../wave/coder-delivery.ts.md)
- [`packages/agent-factory/src/wave/contracts.ts`](../wave/contracts.ts.md)
- [`packages/agent-factory/src/wave/orchestrator-session.ts`](../wave/orchestrator-session.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)
- [`packages/agent-factory/src/wave/wave-remove.ts`](../wave/wave-remove.ts.md)
- [`packages/agent-factory/src/wave/wave-runner.ts`](../wave/wave-runner.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](../wave/wave-task-steps.ts.md)
- [`packages/agent-factory/src/wave/wave-test-kit.ts`](../wave/wave-test-kit.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](../wave/wave-views.ts.md)
- [`packages/agent-factory/src/workspace/runner-test-kit.ts`](../workspace/runner-test-kit.ts.md)
- [`packages/agent-factory/src/workspace/workspace-full-run.ts`](../workspace/workspace-full-run.ts.md)
- [`packages/agent-factory/src/workspace/workspace-land.ts`](../workspace/workspace-land.ts.md)
- [`packages/agent-factory/src/workspace/workspace-records.ts`](../workspace/workspace-records.ts.md)
- [`packages/agent-factory/src/workspace/workspace-turns.ts`](../workspace/workspace-turns.ts.md)
- [`packages/agent-factory/src/workspace/workspaces.ts`](../workspace/workspaces.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`withLock`](#interface-withLock) | re-export | ×20 | ×24 |  | `packages/agent-factory/src/base/lock.ts:20` |
| [`unlockFile`](#interface-unlockFile) | re-export | ×15 | ×25 |  | `packages/agent-factory/src/base/lock.ts:20` |
| [`lockHeld`](#interface-lockHeld) | re-export | ×14 | ×17 |  | `packages/agent-factory/src/base/lock.ts:20` |
| [`lockFile`](#interface-lockFile) | re-export | ×10 | ×10 |  | `packages/agent-factory/src/base/lock.ts:20` |
| [`procStart`](#interface-procStart) | re-export | ×6 | ×7 |  | `packages/agent-factory/src/base/lock.ts:20` |
| [`lockHolderPid`](#interface-lockHolderPid) | re-export | ×5 | ×5 |  | `packages/agent-factory/src/base/lock.ts:20` |
| [`procAlive`](#interface-procAlive) | re-export | ×5 | ×5 |  | `packages/agent-factory/src/base/lock.ts:20` |
| [`lockRunner`](#interface-lockRunner) | function | ×4 | ×4 | The runner holding the lock file `path`: its pid when that process runs with `id` among its arguments, else null. | `packages/agent-factory/src/base/lock.ts:23-27` |
| [`startRunner`](#interface-startRunner) | function | ×4 | ×5 | Starts `bun &lt;argv>` detached in `cwd` (`spawnDetached`), output appended to `log`, with the `runnerEnv` of `env` plus… | `packages/agent-factory/src/base/lock.ts:45-60` |
| [`handLockFile`](#interface-handLockFile) | re-export | ×2 | ×2 |  | `packages/agent-factory/src/base/lock.ts:20` |
| [`RunnerStart`](#interface-RunnerStart) | type | ×0 | ×0 |  | `packages/agent-factory/src/base/lock.ts:29-38` |

<a id="interface-withLock"></a>

**`withLock`** · `packages/agent-factory/src/base/lock.ts:20` · re-export · ×20 files · ×24 uses

<a id="interface-unlockFile"></a>

**`unlockFile`** · `packages/agent-factory/src/base/lock.ts:20` · re-export · ×15 files · ×25 uses

<a id="interface-lockHeld"></a>

**`lockHeld`** · `packages/agent-factory/src/base/lock.ts:20` · re-export · ×14 files · ×17 uses

<a id="interface-lockFile"></a>

**`lockFile`** · `packages/agent-factory/src/base/lock.ts:20` · re-export · ×10 files · ×10 uses

<a id="interface-procStart"></a>

**`procStart`** · `packages/agent-factory/src/base/lock.ts:20` · re-export · ×6 files · ×7 uses

<a id="interface-lockHolderPid"></a>

**`lockHolderPid`** · `packages/agent-factory/src/base/lock.ts:20` · re-export · ×5 files · ×5 uses

<a id="interface-procAlive"></a>

**`procAlive`** · `packages/agent-factory/src/base/lock.ts:20` · re-export · ×5 files · ×5 uses

<a id="interface-lockRunner"></a>

**`lockRunner`** · `packages/agent-factory/src/base/lock.ts:23-27` · function · ×4 files · ×4 uses

```ts
export async function lockRunner(path: string, id: string): Promise<number | null>
```

The runner holding the lock file `path`: its pid when that process runs with `id` among its arguments, else null.

<a id="interface-startRunner"></a>

**`startRunner`** · `packages/agent-factory/src/base/lock.ts:45-60` · function · ×4 files · ×5 uses

```ts
export async function startRunner(runner: RunnerStart): Promise<void>
```

Starts `bun <argv>` detached in `cwd` (`spawnDetached`), output appended to `log`, with the `runnerEnv` of
`env` plus `vars`, and hands it the lock file `lock`, which the caller holds. A runner that does not start
releases the lock and throws.

<a id="interface-handLockFile"></a>

**`handLockFile`** · `packages/agent-factory/src/base/lock.ts:20` · re-export · ×2 files · ×2 uses

<a id="interface-RunnerStart"></a>

**`RunnerStart`** · `packages/agent-factory/src/base/lock.ts:29-38` · type · ×0 files · ×0 uses

```ts
export type RunnerStart
```
