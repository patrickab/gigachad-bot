# `packages/agent-factory/src/base/job.ts`

The shared lifecycle of detached background jobs: start, state, listing, stop and the runner's end.

Gate proofs, land hooks, scouts and the architect all run as their own processes that outlive the call that started them. Each kind supplies its paths, record and work; this file handles the pid lock and tells running, ended and interrupted jobs apart. Tasks and waves have lifecycles of their own.

Consumes:
- A job kind's description: runner file, lock and log paths, how its record is read and when it counts as ended
- The pid locks and the detached spawn of the factory

Provides:
- A job whose runner died reads as interrupted, never as running
- Undoing of a job's declaration when its runner does not start
- Listing of the jobs one Pi session started, leaving out those whose record cannot be read

Invariants:
- The lock is read before the record, and a runner writes its end before it gives the lock up; swapping either order can show a finished job as interrupted
- The job id is among the runner's arguments: that is how a live runner is recognized

State:
- The lock and log file of each job, at paths its kind chooses

Facts:
- A runner whose work throws exits with 1 after releasing the lock; the error goes only to its log

## Directory

- [`packages/agent-factory/src/base/`](../base.md)

## Imports

- [`packages/agent-factory/src/base/lock.ts`](lock.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](spawn.ts.md)
- [`packages/agent-factory/src/base/util.ts`](util.ts.md)

## Imported by

- [`packages/agent-factory/src/agents/explainer-runner.ts`](../agents/explainer-runner.ts.md)
- [`packages/agent-factory/src/agents/explainers.ts`](../agents/explainers.ts.md)
- [`packages/agent-factory/src/agents/scout-runner.ts`](../agents/scout-runner.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](../agents/scouts.ts.md)
- [`packages/agent-factory/src/central-worktree/proof.ts`](../central-worktree/proof.ts.md)
- [`packages/agent-factory/src/plan/architect-runner.ts`](../plan/architect-runner.ts.md)
- [`packages/agent-factory/src/plan/architect.ts`](../plan/architect.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](../plan/plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-due.ts`](../plan/plan-due.ts.md)
- [`packages/agent-factory/src/plan/plan-standing.ts`](../plan/plan-standing.ts.md)
- [`packages/agent-factory/src/plan/plan-views.ts`](../plan/plan-views.ts.md)
- [`packages/agent-factory/src/plan/planner-runner.ts`](../plan/planner-runner.ts.md)
- [`packages/agent-factory/src/plan/planner.ts`](../plan/planner.ts.md)
- [`packages/agent-factory/src/task/land-hook.ts`](../task/land-hook.ts.md)
- [`packages/agent-factory/src/wave/gates-prove-runner.ts`](../wave/gates-prove-runner.ts.md)
- [`packages/agent-factory/src/wave/release-promotion.ts`](../wave/release-promotion.ts.md)
- [`packages/agent-factory/src/workspace/workspace-land-runner.ts`](../workspace/workspace-land-runner.ts.md)
- [`packages/agent-factory/src/workspace/workspace-land.ts`](../workspace/workspace-land.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review-runner.ts`](../workspace/workspace-review-runner.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review.ts`](../workspace/workspace-review.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`JobKind`](#interface-JobKind) | interface | ×9 | ×9 | A kind of detached job; its own module (proofs, land hooks, scouts, architect) owns its paths and its record. | `packages/agent-factory/src/base/job.ts:16-31` |
| [`readJob`](#interface-readJob) | function | ×9 | ×12 |  | `packages/agent-factory/src/base/job.ts:68-73` |
| [`runJob`](#interface-runJob) | function | ×9 | ×9 | The runner process's main: `run` writes the kind's end, then the lock is given up and the process exits. | `packages/agent-factory/src/base/job.ts:90-100` |
| [`startJob`](#interface-startJob) | function | ×9 | ×11 | Starts job `id`'s runner under its lock: `declare` runs while this process holds it, `discard` undoes it when the… | `packages/agent-factory/src/base/job.ts:40-66` |
| [`Job`](#interface-Job) | interface | ×3 | ×3 |  | `packages/agent-factory/src/base/job.ts:33-37` |
| [`jobsOf`](#interface-jobsOf) | function | ×2 | ×2 | The jobs Pi session `origin` started; a job whose record does not read is skipped. | `packages/agent-factory/src/base/job.ts:76-79` |
| [`stopJob`](#interface-stopJob) | function | ×2 | ×2 |  | `packages/agent-factory/src/base/job.ts:81-87` |
| [`JobState`](#interface-JobState) | type | ×0 | ×0 |  | `packages/agent-factory/src/base/job.ts:13` |

<a id="interface-JobKind"></a>

**`JobKind`** · `packages/agent-factory/src/base/job.ts:16-31` · interface · ×9 files · ×9 uses

```ts
export interface JobKind<JobRecord>
```

A kind of detached job; its own module (proofs, land hooks, scouts, architect) owns its paths and its record.

<a id="interface-readJob"></a>

**`readJob`** · `packages/agent-factory/src/base/job.ts:68-73` · function · ×9 files · ×12 uses

```ts
export async function readJob<R>(kind: JobKind<R>, id: string): Promise<Job<R>>
```

<a id="interface-runJob"></a>

**`runJob`** · `packages/agent-factory/src/base/job.ts:90-100` · function · ×9 files · ×9 uses

```ts
export async function runJob<R>(kind: JobKind<R>, id: string, run: () => Promise<void>): Promise<never>
```

The runner process's main: `run` writes the kind's end, then the lock is given up and the process exits.

<a id="interface-startJob"></a>

**`startJob`** · `packages/agent-factory/src/base/job.ts:40-66` · function · ×9 files · ×11 uses

```ts
export async function startJob<R>(
  kind: JobKind<R>,
  id: string,
  launch: {
    env: RunnerEnv;
    vars?: RunnerEnv;
    cwd: string;
    args?: string[];
    /** Writes the declaration; runs while the starter holds the lock. */
    declare?: () => Promise<void>;
    /** Undoes the declaration when the runner did not start. */
    discard?: () => Promise<void>;
  },
): Promise<void>
```

Starts job `id`'s runner under its lock: `declare` runs while this process holds it, `discard` undoes it when the runner did not start.

<a id="interface-Job"></a>

**`Job`** · `packages/agent-factory/src/base/job.ts:33-37` · interface · ×3 files · ×3 uses

```ts
export interface Job<JobRecord>
```

<a id="interface-jobsOf"></a>

**`jobsOf`** · `packages/agent-factory/src/base/job.ts:76-79` · function · ×2 files · ×2 uses

```ts
export async function jobsOf<R>(kind: JobKind<R>, origin: string): Promise<Job<R>[]>
```

The jobs Pi session `origin` started; a job whose record does not read is skipped.

<a id="interface-stopJob"></a>

**`stopJob`** · `packages/agent-factory/src/base/job.ts:81-87` · function · ×2 files · ×2 uses

```ts
export async function stopJob<R>(kind: JobKind<R>, id: string): Promise<void>
```

<a id="interface-JobState"></a>

**`JobState`** · `packages/agent-factory/src/base/job.ts:13` · type · ×0 files · ×0 uses

```ts
export type JobState
```
