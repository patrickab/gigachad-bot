# `packages/memory-store/ts/repo_map/explore/recorded-jobs.ts`

Runs exploring agents so that their work survives an aborted run: a later run collects what was left open.

Exploring a repository takes many agent runs, and an abort would otherwise waste those already started. The passes that follow workflows, examine folders and explain findings all run their agents through this file, and supply the request and what an agent's answer is worth.

Consumes:
- The scout engine, which starts and awaits agents and gives missed paths one retry
- The scout log of the map's store
- From each pass: the request, the job to record and an accept step that takes a scout's report and typed answer, stores or refuses them and bears them twice

Provides:
- What was done and what was missed with reasons, and which of the missed may still be worked on
- The step the passes build their accept from: a report that cannot be read is refused with the error's message, else the pass stores what was read

Invariants:
- An answer is accepted before its scout is settled: an abort in between repeats the acceptance and loses nothing
- A scout that may still run stays open, and the caller must give its paths to no other one in this run
- A scout is settled in the exploration it was recorded for, also when the factory joined another exploration's start to it

State:
- None of its own: open and settled scouts live in the scout log

Facts:
- A refusal settles the scout as failed with its reason; any error an accept step throws ends the run and leaves the scout open, so only reading belongs in the part that may refuse
- A scout without a report is not handed to the accept step, also when it has a typed answer
- The factory can answer a start with a scout it already runs on the same request; one that is recorded already is not recorded again

## Directory

- [`packages/memory-store/ts/repo_map/explore/`](../explore.md)

## Imports

- [`packages/memory-store/ts/repo_map/explore/records.ts`](records.ts.md)
- [`packages/memory-store/ts/repo_map/explore/types.ts`](types.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/scout-rounds.ts`](../scouting/scout-rounds.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/types.ts`](../scouting/types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/explore/decoupling-pass.ts`](decoupling-pass.ts.md)
- [`packages/memory-store/ts/repo_map/explore/explain-pass.ts`](explain-pass.ts.md)
- [`packages/memory-store/ts/repo_map/explore/findings.ts`](findings.ts.md)
- [`packages/memory-store/ts/repo_map/explore/workflow-pass.ts`](workflow-pass.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`acceptIfReadable`](#interface-acceptIfReadable) | function | ×3 | ×3 | Refuses a report that `read` throws on, with its message; else `accept` stores what was read. | `packages/memory-store/ts/repo_map/explore/recorded-jobs.ts:73-84` |
| [`collectOpenJobs`](#interface-collectOpenJobs) | function | ×3 | ×4 | Waits for the scouts of `kinds` an aborted run of this exploration left open and settles them; starts none. | `packages/memory-store/ts/repo_map/explore/recorded-jobs.ts:61-70` |
| [`runRecordedJobs`](#interface-runRecordedJobs) | function | ×3 | ×3 | One recorded scout per job, then one retry for the paths it missed. | `packages/memory-store/ts/repo_map/explore/recorded-jobs.ts:37-58` |
| [`pathsOfJob`](#interface-pathsOfJob) | function | ×2 | ×3 | The names under which outcomes list what a job works on. | `packages/memory-store/ts/repo_map/explore/recorded-jobs.ts:22-34` |
| [`WORKFLOW_LIST_LABEL`](#interface-WORKFLOW_LIST_LABEL) | constant | ×1 | ×1 | The one path of a workflow-list job. | `packages/memory-store/ts/repo_map/explore/recorded-jobs.ts:11` |

<a id="interface-acceptIfReadable"></a>

**`acceptIfReadable`** · `packages/memory-store/ts/repo_map/explore/recorded-jobs.ts:73-84` · function · ×3 files · ×3 uses

```ts
export async function acceptIfReadable<Content>(
  read: () => Content,
  accept: (content: Content) => Promise<AcceptedReport>,
): Promise<ReportVerdict>
```

Refuses a report that `read` throws on, with its message; else `accept` stores what was read.

<a id="interface-collectOpenJobs"></a>

**`collectOpenJobs`** · `packages/memory-store/ts/repo_map/explore/recorded-jobs.ts:61-70` · function · ×3 files · ×4 uses

```ts
export async function collectOpenJobs(pass: RecordedPass, kinds: readonly ExplorationJob["kind"][]): Promise<RecordedOutcome>
```

Waits for the scouts of `kinds` an aborted run of this exploration left open and settles them; starts none.

<a id="interface-runRecordedJobs"></a>

**`runRecordedJobs`** · `packages/memory-store/ts/repo_map/explore/recorded-jobs.ts:37-58` · function · ×3 files · ×3 uses

```ts
export async function runRecordedJobs(pass: RecordedPass, jobs: readonly ScoutJob[]): Promise<RecordedOutcome>
```

One recorded scout per job, then one retry for the paths it missed.

<a id="interface-pathsOfJob"></a>

**`pathsOfJob`** · `packages/memory-store/ts/repo_map/explore/recorded-jobs.ts:22-34` · function · ×2 files · ×3 uses

```ts
export function pathsOfJob(job: ExplorationJob): string[]
```

The names under which outcomes list what a job works on.

<a id="interface-WORKFLOW_LIST_LABEL"></a>

**`WORKFLOW_LIST_LABEL`** · `packages/memory-store/ts/repo_map/explore/recorded-jobs.ts:11` · constant · ×1 files · ×1 uses

```ts
export const WORKFLOW_LIST_LABEL
```

The one path of a workflow-list job.
