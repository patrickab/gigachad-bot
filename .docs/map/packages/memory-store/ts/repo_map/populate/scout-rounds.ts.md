# `packages/memory-store/ts/repo_map/populate/scout-rounds.ts`

The scout engine: starts scouts through the factory command, reads each answer into a ScoutRun, checks every job…

## Directory

- [`packages/memory-store/ts/repo_map/populate/`](../populate.md)

## Imports

- [`packages/memory-store/ts/repo_map/populate/types.ts`](types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/populate/fan-out.ts`](fan-out.ts.md)
- [`packages/memory-store/ts/repo_map/populate/overview-pass.ts`](overview-pass.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ScoutPass`](#interface-ScoutPass) | interface | ×2 | ×2 | What a pass supplies to run its scouts. | `packages/memory-store/ts/repo_map/populate/scout-rounds.ts:28-35` |
| [`runScoutJobs`](#interface-runScoutJobs) | function | ×2 | ×2 | One scout per job, checked; then one retry per job with missed paths, for those paths only, checked again. Outcomes in… | `packages/memory-store/ts/repo_map/populate/scout-rounds.ts:81-98` |
| [`MAX_CONCURRENT_SCOUTS`](#interface-MAX_CONCURRENT_SCOUTS) | constant | ×1 | ×0 |  | `packages/memory-store/ts/repo_map/populate/scout-rounds.ts:19` |
| [`JobOutcome`](#interface-JobOutcome) | interface | ×0 | ×0 | written and missed together are the job's paths, in their order; scoutRuns: the first run, then the retry if one was… | `packages/memory-store/ts/repo_map/populate/scout-rounds.ts:44-48` |
| [`ScoutJob`](#interface-ScoutJob) | interface | ×0 | ×0 | The paths one scout is asked for (files or directories); deliveryDirectory: absolute, of the first run. | `packages/memory-store/ts/repo_map/populate/scout-rounds.ts:38-41` |
| [`ScoutRequest`](#interface-ScoutRequest) | interface | ×0 | ×0 | What one scout is asked for. writes: the `writes` param of scouts.start, left out of the params when undefined. | `packages/memory-store/ts/repo_map/populate/scout-rounds.ts:22-25` |

<a id="interface-ScoutPass"></a>

**`ScoutPass`** · `packages/memory-store/ts/repo_map/populate/scout-rounds.ts:28-35` · interface · ×2 files · ×2 uses

```ts
export interface ScoutPass
```

What a pass supplies to run its scouts.

<a id="interface-runScoutJobs"></a>

**`runScoutJobs`** · `packages/memory-store/ts/repo_map/populate/scout-rounds.ts:81-98` · function · ×2 files · ×2 uses

```ts
export async function runScoutJobs(pass: ScoutPass, jobs: readonly ScoutJob[]): Promise<JobOutcome[]>
```

One scout per job, checked; then one retry per job with missed paths, for those paths only, checked again. Outcomes in job order.

<a id="interface-MAX_CONCURRENT_SCOUTS"></a>

**`MAX_CONCURRENT_SCOUTS`** · `packages/memory-store/ts/repo_map/populate/scout-rounds.ts:19` · constant · ×1 files · ×0 uses

```ts
export const MAX_CONCURRENT_SCOUTS
```

<a id="interface-JobOutcome"></a>

**`JobOutcome`** · `packages/memory-store/ts/repo_map/populate/scout-rounds.ts:44-48` · interface · ×0 files · ×0 uses

```ts
export interface JobOutcome
```

written and missed together are the job's paths, in their order; scoutRuns: the first run, then the retry if one was made.

<a id="interface-ScoutJob"></a>

**`ScoutJob`** · `packages/memory-store/ts/repo_map/populate/scout-rounds.ts:38-41` · interface · ×0 files · ×0 uses

```ts
export interface ScoutJob
```

The paths one scout is asked for (files or directories); deliveryDirectory: absolute, of the first run.

<a id="interface-ScoutRequest"></a>

**`ScoutRequest`** · `packages/memory-store/ts/repo_map/populate/scout-rounds.ts:22-25` · interface · ×0 files · ×0 uses

```ts
export interface ScoutRequest
```

What one scout is asked for. writes: the `writes` param of scouts.start, left out of the params when undefined.
