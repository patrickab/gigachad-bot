# `packages/memory-store/ts/repo_map/explore/recorded-jobs.ts`

Runs exploring scouts whose jobs survive an abort: each is recorded before it is waited for and settled once its report…

## Directory

- [`packages/memory-store/ts/repo_map/explore/`](../explore.md)

## Imports

- [`packages/memory-store/ts/plugin-kit.ts`](../../plugin-kit.ts.md)
- [`packages/memory-store/ts/repo_map/explore/records.ts`](records.ts.md)
- [`packages/memory-store/ts/repo_map/explore/types.ts`](types.ts.md)
- [`packages/memory-store/ts/repo_map/populate/scout-rounds.ts`](../populate/scout-rounds.ts.md)
- [`packages/memory-store/ts/repo_map/populate/types.ts`](../populate/types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/explore/decoupling-pass.ts`](decoupling-pass.ts.md)
- [`packages/memory-store/ts/repo_map/explore/judge-pass.ts`](judge-pass.ts.md)
- [`packages/memory-store/ts/repo_map/explore/workflow-pass.ts`](workflow-pass.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`collectOpenJobs`](#interface-collectOpenJobs) | function | ×3 | ×4 | Waits for the scouts of `kinds` an aborted run of this exploration left open and settles them; starts none. | `packages/memory-store/ts/repo_map/explore/recorded-jobs.ts:72-81` |
| [`runRecordedJobs`](#interface-runRecordedJobs) | function | ×3 | ×3 | One recorded scout per job, then one retry for the paths it missed. | `packages/memory-store/ts/repo_map/explore/recorded-jobs.ts:48-69` |
| [`pathsOfJob`](#interface-pathsOfJob) | function | ×2 | ×4 | The keys under which the scout engine and the outcomes name what a job works on. | `packages/memory-store/ts/repo_map/explore/recorded-jobs.ts:34-45` |
| [`WORKFLOW_LIST_LABEL`](#interface-WORKFLOW_LIST_LABEL) | constant | ×1 | ×1 | The one path of a workflow-list job. | `packages/memory-store/ts/repo_map/explore/recorded-jobs.ts:23` |

<a id="interface-collectOpenJobs"></a>

**`collectOpenJobs`** · `packages/memory-store/ts/repo_map/explore/recorded-jobs.ts:72-81` · function · ×3 files · ×4 uses

```ts
export async function collectOpenJobs(pass: RecordedPass, kinds: readonly ExplorationJob["kind"][]): Promise<RecordedOutcome>
```

Waits for the scouts of `kinds` an aborted run of this exploration left open and settles them; starts none.

<a id="interface-runRecordedJobs"></a>

**`runRecordedJobs`** · `packages/memory-store/ts/repo_map/explore/recorded-jobs.ts:48-69` · function · ×3 files · ×3 uses

```ts
export async function runRecordedJobs(pass: RecordedPass, jobs: readonly ScoutJob[]): Promise<RecordedOutcome>
```

One recorded scout per job, then one retry for the paths it missed.

<a id="interface-pathsOfJob"></a>

**`pathsOfJob`** · `packages/memory-store/ts/repo_map/explore/recorded-jobs.ts:34-45` · function · ×2 files · ×4 uses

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
