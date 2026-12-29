# `packages/agent-factory/src/base/job.ts`

The shared lifecycle of detached background jobs: start, state, listing, stop and the runner's end.

Gate proofs, land hooks, scouts, the architect and the planner run as their own processes that outlive the call that started them. Each kind supplies its paths, record and work; this file handles the pid lock and tells running, ended and interrupted jobs apart, and also keeps the job records of the two plan agents, architect and planner. Tasks and waves have lifecycles of their own.

Consumes:
- A job kind's description: runner file, lock and log paths, how its record is read and when it counts as ended
- The pid locks and the detached spawn of the factory
- memory-store's append-only log and the factory home, for the plan agents' job records

Provides:
- A job whose runner died reads as interrupted, never as running
- Undoing of a job's declaration when its runner does not start
- Listing of the jobs one Pi session started, leaving out those whose record cannot be read
- For plan agents, the record layout `<factory home>/<folder>/<URI-encoded id>/` with `log.jsonl`, `lock` and `runner.log`, and an empty marker `<directory>.changed` rewritten after every logged event

Invariants:
- The lock is read before the record, and a runner writes its end before it gives the lock up; swapping either order can show a finished job as interrupted
- The job id is among the runner's arguments: that is how a live runner is recognized

State:
- The lock and log file of each job, at paths its kind chooses
- The plan agents' event logs and change markers below the factory home

Facts:
- A runner whose work throws exits with 1 after releasing the lock; the error goes only to its log
- A change marker that cannot be written fails nothing: the event is already recorded

## Directory

- [`packages/agent-factory/src/base/`](../base.md)

## Imports

- [`packages/agent-factory/src/base/home.ts`](home.ts.md)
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
| [`JobKind`](#interface-JobKind) | interface | ×9 | ×9 | A kind of detached job; its own module (proofs, land hooks, scouts, architect) owns its paths and its record. | `packages/agent-factory/src/base/job.ts:21-36` |
| [`runJob`](#interface-runJob) | function | ×9 | ×9 | The runner process's main: `run` writes the kind's end, then the lock is given up and the process exits. | `packages/agent-factory/src/base/job.ts:125-135` |
| [`startJob`](#interface-startJob) | function | ×9 | ×10 | Starts job `id`'s runner under its lock: `declare` runs while this process holds it, `discard` undoes it when the… | `packages/agent-factory/src/base/job.ts:70-96` |
| [`readJob`](#interface-readJob) | function | ×8 | ×11 |  | `packages/agent-factory/src/base/job.ts:98-103` |
| [`Job`](#interface-Job) | interface | ×3 | ×3 |  | `packages/agent-factory/src/base/job.ts:38-42` |
| [`jobsOf`](#interface-jobsOf) | function | ×2 | ×2 | The jobs Pi session `origin` started; a job whose record is gone or cannot be read is skipped, the latter logged. | `packages/agent-factory/src/base/job.ts:106-114` |
| [`planJobRecords`](#interface-planJobRecords) | function | ×2 | ×2 | The records of a plan agent's jobs in `&lt;factory home>/&lt;folder>/`: per job id a directory, the id URI-encoded, with… | `packages/agent-factory/src/base/job.ts:48-67` |
| [`stopJob`](#interface-stopJob) | function | ×2 | ×2 |  | `packages/agent-factory/src/base/job.ts:116-122` |
| [`JobState`](#interface-JobState) | type | ×0 | ×0 |  | `packages/agent-factory/src/base/job.ts:18` |

<a id="interface-JobKind"></a>

**`JobKind`** · `packages/agent-factory/src/base/job.ts:21-36` · interface · ×9 files · ×9 uses

```ts
export interface JobKind<JobRecord>
```

A kind of detached job; its own module (proofs, land hooks, scouts, architect) owns its paths and its record.

<a id="interface-runJob"></a>

**`runJob`** · `packages/agent-factory/src/base/job.ts:125-135` · function · ×9 files · ×9 uses

```ts
export async function runJob<R>(kind: JobKind<R>, id: string, run: () => Promise<void>): Promise<never>
```

The runner process's main: `run` writes the kind's end, then the lock is given up and the process exits.

<a id="interface-startJob"></a>

**`startJob`** · `packages/agent-factory/src/base/job.ts:70-96` · function · ×9 files · ×10 uses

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

<a id="interface-readJob"></a>

**`readJob`** · `packages/agent-factory/src/base/job.ts:98-103` · function · ×8 files · ×11 uses

```ts
export async function readJob<R>(kind: JobKind<R>, id: string): Promise<Job<R>>
```

<a id="interface-Job"></a>

**`Job`** · `packages/agent-factory/src/base/job.ts:38-42` · interface · ×3 files · ×3 uses

```ts
export interface Job<JobRecord>
```

<a id="interface-jobsOf"></a>

**`jobsOf`** · `packages/agent-factory/src/base/job.ts:106-114` · function · ×2 files · ×2 uses

```ts
export async function jobsOf<R>(kind: JobKind<R>, origin: string): Promise<Job<R>[]>
```

The jobs Pi session `origin` started; a job whose record is gone or cannot be read is skipped, the latter logged.

<a id="interface-planJobRecords"></a>

**`planJobRecords`** · `packages/agent-factory/src/base/job.ts:48-67` · function · ×2 files · ×2 uses

```ts
export function planJobRecords<Event extends Record<string, unknown>>(folder: string, kind: ReturnType<typeof record>)
```

The records of a plan agent's jobs in `<factory home>/<folder>/`: per job id a directory, the id URI-encoded, with
`log.jsonl`, `lock` and `runner.log`. Every append rewrites the empty marker beside it, `<directory>.changed`.

<a id="interface-stopJob"></a>

**`stopJob`** · `packages/agent-factory/src/base/job.ts:116-122` · function · ×2 files · ×2 uses

```ts
export async function stopJob<R>(kind: JobKind<R>, id: string): Promise<void>
```

<a id="interface-JobState"></a>

**`JobState`** · `packages/agent-factory/src/base/job.ts:18` · type · ×0 files · ×0 uses

```ts
export type JobState
```
