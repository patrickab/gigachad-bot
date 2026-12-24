# `packages/agent-factory/src/base/lock.ts`

Processes and the pid locks of the factory's runners (a task's, a wave's, a proof's, a scout's).

## Directory

- [`packages/agent-factory/src/base/`](../base.md)

## Imports

- [`packages/agent-factory/src/base/run.ts`](run.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](spawn.ts.md)

## Imported by

- [`packages/agent-factory/src/agents/scout-runner.ts`](../agents/scout-runner.ts.md)
- [`packages/agent-factory/src/agents/tool-server-runner.ts`](../agents/tool-server-runner.ts.md)
- [`packages/agent-factory/src/agents/tool-server.ts`](../agents/tool-server.ts.md)
- [`packages/agent-factory/src/base/dependency-checkouts.ts`](dependency-checkouts.ts.md)
- [`packages/agent-factory/src/base/job.ts`](job.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](../plan/plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](../plan/plan-landing.ts.md)
- [`packages/agent-factory/src/plan/target-sync.ts`](../plan/target-sync.ts.md)
- [`packages/agent-factory/src/pool/pi-slot-host-runner.ts`](../pool/pi-slot-host-runner.ts.md)
- [`packages/agent-factory/src/pool/pi-slot-host.ts`](../pool/pi-slot-host.ts.md)
- [`packages/agent-factory/src/pool/pi-slots.ts`](../pool/pi-slots.ts.md)
- [`packages/agent-factory/src/pool/pool.ts`](../pool/pool.ts.md)
- [`packages/agent-factory/src/release.ts`](../release.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/task/core-test-kit.ts`](../task/core-test-kit.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/runner.ts`](../task/runner.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/wave/contracts.ts`](../wave/contracts.ts.md)
- [`packages/agent-factory/src/wave/gates-prove.ts`](../wave/gates-prove.ts.md)
- [`packages/agent-factory/src/wave/orchestrator-session.ts`](../wave/orchestrator-session.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)
- [`packages/agent-factory/src/wave/wave-remove.ts`](../wave/wave-remove.ts.md)
- [`packages/agent-factory/src/wave/wave-runner.ts`](../wave/wave-runner.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](../wave/wave-task-steps.ts.md)
- [`packages/agent-factory/src/wave/wave-test-kit.ts`](../wave/wave-test-kit.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](../wave/wave-views.ts.md)
- [`packages/agent-factory/src/workspace/target-moved-runner.ts`](../workspace/target-moved-runner.ts.md)
- [`packages/agent-factory/src/workspace/workspace-full-run.ts`](../workspace/workspace-full-run.ts.md)
- [`packages/agent-factory/src/workspace/workspace-turns.ts`](../workspace/workspace-turns.ts.md)
- [`packages/agent-factory/src/workspace/workspaces.ts`](../workspace/workspaces.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`withLock`](#interface-withLock) | re-export | ×14 | ×16 |  | `packages/agent-factory/src/base/lock.ts:18` |
| [`unlockFile`](#interface-unlockFile) | re-export | ×13 | ×18 |  | `packages/agent-factory/src/base/lock.ts:18` |
| [`lockFile`](#interface-lockFile) | re-export | ×9 | ×9 |  | `packages/agent-factory/src/base/lock.ts:18` |
| [`lockHeld`](#interface-lockHeld) | re-export | ×9 | ×13 |  | `packages/agent-factory/src/base/lock.ts:18` |
| [`startRunner`](#interface-startRunner) | function | ×5 | ×5 | Starts `bun &lt;argv>` detached in `cwd` (`spawnDetached`), output appended to `log`, with the `inheritableEnv` of `env`… | `packages/agent-factory/src/base/lock.ts:47-59` |
| [`lockRunner`](#interface-lockRunner) | function | ×4 | ×4 | The runner holding the lock file `path`: its pid when that process runs with `id` among its arguments, else null. | `packages/agent-factory/src/base/lock.ts:30-34` |
| [`handLockFile`](#interface-handLockFile) | function | ×1 | ×1 | Passes the lock file `path` to the process `pid` (a runner this process spawned); only while this process holds it. | `packages/agent-factory/src/base/lock.ts:37-40` |
| [`procAlive`](#interface-procAlive) | function | ×1 | ×1 | Liveness from `/proc`: the pid runs and its start time is `start`, which a reused pid never repeats. | `packages/agent-factory/src/base/lock.ts:25-27` |
| [`procStart`](#interface-procStart) | re-export | ×1 | ×1 |  | `packages/agent-factory/src/base/lock.ts:18` |

<a id="interface-withLock"></a>

**`withLock`** · `packages/agent-factory/src/base/lock.ts:18` · re-export · ×14 files · ×16 uses

<a id="interface-unlockFile"></a>

**`unlockFile`** · `packages/agent-factory/src/base/lock.ts:18` · re-export · ×13 files · ×18 uses

<a id="interface-lockFile"></a>

**`lockFile`** · `packages/agent-factory/src/base/lock.ts:18` · re-export · ×9 files · ×9 uses

<a id="interface-lockHeld"></a>

**`lockHeld`** · `packages/agent-factory/src/base/lock.ts:18` · re-export · ×9 files · ×13 uses

<a id="interface-startRunner"></a>

**`startRunner`** · `packages/agent-factory/src/base/lock.ts:47-59` · function · ×5 files · ×5 uses

```ts
export async function startRunner(runner: { lock: string; argv: string[]; env: RunnerEnv; vars?: RunnerEnv; log: string; cwd: string }): Promise<void>
```

Starts `bun <argv>` detached in `cwd` (`spawnDetached`), output appended to `log`, with the `inheritableEnv` of
`env` plus `vars`, and hands it the lock file `lock`, which the caller holds. A runner that does not start
releases the lock and throws.

<a id="interface-lockRunner"></a>

**`lockRunner`** · `packages/agent-factory/src/base/lock.ts:30-34` · function · ×4 files · ×4 uses

```ts
export async function lockRunner(path: string, id: string): Promise<number | null>
```

The runner holding the lock file `path`: its pid when that process runs with `id` among its arguments, else null.

<a id="interface-handLockFile"></a>

**`handLockFile`** · `packages/agent-factory/src/base/lock.ts:37-40` · function · ×1 files · ×1 uses

```ts
export async function handLockFile(path: string, pid: number): Promise<void>
```

Passes the lock file `path` to the process `pid` (a runner this process spawned); only while this process holds it.

<a id="interface-procAlive"></a>

**`procAlive`** · `packages/agent-factory/src/base/lock.ts:25-27` · function · ×1 files · ×1 uses

```ts
export async function procAlive(pid: number, start: string): Promise<boolean>
```

Liveness from `/proc`: the pid runs and its start time is `start`, which a reused pid never repeats.

<a id="interface-procStart"></a>

**`procStart`** · `packages/agent-factory/src/base/lock.ts:18` · re-export · ×1 files · ×1 uses
