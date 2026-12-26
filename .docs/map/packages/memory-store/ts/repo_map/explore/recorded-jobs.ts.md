# `packages/memory-store/ts/repo_map/explore/recorded-jobs.ts`

Runs exploring agents so that their work survives an aborted run: a later run collects what was left open.

Exploring a repository takes many agent runs, and an abort would otherwise waste those already started. The passes that follow workflows, examine folders and explain findings all run their agents through this file, and supply the request and what a report is worth.

Consumes:
- The scout engine, which starts and awaits agents and gives missed paths one retry
- The scout log of the map's store
- From each pass: the request, the job to record and an accept step that bears the same report twice

Provides:
- What was done and what was missed with reasons, and which of the missed may still be worked on

Invariants:
- A report is accepted before its scout is settled: an abort in between repeats the acceptance and loses nothing
- A scout that may still run stays open, and the caller must give its paths to no other scout in this run
- A scout is settled in the exploration it was recorded for, also when the factory joined another exploration's start to it

State:
- None of its own: open and settled scouts live in the scout log

Facts:
- A store or system error while a report is accepted ends the run and leaves the scout open; other errors count as an unusable report
- A pass must therefore report a fault of the report as a plain error, not as a memory-store error
- The factory can answer a start with a scout it already runs on the same request; one that is recorded already is not recorded again

## Directory

- [`packages/memory-store/ts/repo_map/explore/`](../explore.md)

## Imports

- [`packages/memory-store/ts/plugin-kit.ts`](../../plugin-kit.ts.md)
- [`packages/memory-store/ts/repo_map/explore/records.ts`](records.ts.md)
- [`packages/memory-store/ts/repo_map/explore/types.ts`](types.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/scout-rounds.ts`](../scouting/scout-rounds.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/types.ts`](../scouting/types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/explore/decoupling-pass.ts`](decoupling-pass.ts.md)
- [`packages/memory-store/ts/repo_map/explore/explain-pass.ts`](explain-pass.ts.md)
- [`packages/memory-store/ts/repo_map/explore/workflow-pass.ts`](workflow-pass.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`collectOpenJobs`](#interface-collectOpenJobs) | function | ×3 | ×4 | Waits for the scouts of `kinds` an aborted run of this exploration left open and settles them; starts none. | `packages/memory-store/ts/repo_map/explore/recorded-jobs.ts:73-82` |
| [`runRecordedJobs`](#interface-runRecordedJobs) | function | ×3 | ×3 | One recorded scout per job, then one retry for the paths it missed. | `packages/memory-store/ts/repo_map/explore/recorded-jobs.ts:49-70` |
| [`pathsOfJob`](#interface-pathsOfJob) | function | ×2 | ×3 | The keys under which the scout engine and the outcomes name what a job works on. | `packages/memory-store/ts/repo_map/explore/recorded-jobs.ts:34-46` |
| [`WORKFLOW_LIST_LABEL`](#interface-WORKFLOW_LIST_LABEL) | constant | ×1 | ×1 | The one path of a workflow-list job. | `packages/memory-store/ts/repo_map/explore/recorded-jobs.ts:23` |

<a id="interface-collectOpenJobs"></a>

**`collectOpenJobs`** · `packages/memory-store/ts/repo_map/explore/recorded-jobs.ts:73-82` · function · ×3 files · ×4 uses

```ts
export async function collectOpenJobs(pass: RecordedPass, kinds: readonly ExplorationJob["kind"][]): Promise<RecordedOutcome>
```

Waits for the scouts of `kinds` an aborted run of this exploration left open and settles them; starts none.

<a id="interface-runRecordedJobs"></a>

**`runRecordedJobs`** · `packages/memory-store/ts/repo_map/explore/recorded-jobs.ts:49-70` · function · ×3 files · ×3 uses

```ts
export async function runRecordedJobs(pass: RecordedPass, jobs: readonly ScoutJob[]): Promise<RecordedOutcome>
```

One recorded scout per job, then one retry for the paths it missed.

<a id="interface-pathsOfJob"></a>

**`pathsOfJob`** · `packages/memory-store/ts/repo_map/explore/recorded-jobs.ts:34-46` · function · ×2 files · ×3 uses

```ts
export function pathsOfJob(job: ExplorationJob): string[]
```

The keys under which the scout engine and the outcomes name what a job works on.

<a id="interface-WORKFLOW_LIST_LABEL"></a>

**`WORKFLOW_LIST_LABEL`** · `packages/memory-store/ts/repo_map/explore/recorded-jobs.ts:23` · constant · ×1 files · ×1 uses

```ts
export const WORKFLOW_LIST_LABEL
```

The one path of a workflow-list job.
