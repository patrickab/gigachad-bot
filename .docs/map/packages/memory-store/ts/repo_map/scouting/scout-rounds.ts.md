# `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts`

The scout engine: starts scouts through the factory command, waits for each to end, checks every job through its pass…

## Directory

- [`packages/memory-store/ts/repo_map/scouting/`](../scouting.md)

## Imports

- [`packages/memory-store/ts/repo_map/scouting/types.ts`](types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/checks/check-pass.ts`](../checks/check-pass.ts.md)
- [`packages/memory-store/ts/repo_map/explore/decoupling-pass.ts`](../explore/decoupling-pass.ts.md)
- [`packages/memory-store/ts/repo_map/explore/judge-pass.ts`](../explore/judge-pass.ts.md)
- [`packages/memory-store/ts/repo_map/explore/recorded-jobs.ts`](../explore/recorded-jobs.ts.md)
- [`packages/memory-store/ts/repo_map/explore/types.ts`](../explore/types.ts.md)
- [`packages/memory-store/ts/repo_map/explore/workflow-pass.ts`](../explore/workflow-pass.ts.md)
- [`packages/memory-store/ts/repo_map/populate/fan-out.ts`](../populate/fan-out.ts.md)
- [`packages/memory-store/ts/repo_map/populate/overview-pass.ts`](../populate/overview-pass.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ScoutPass`](#interface-ScoutPass) | interface | ×4 | ×4 | What a pass supplies to run its scouts. | `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:39-48` |
| [`ScoutRequest`](#interface-ScoutRequest) | interface | ×4 | ×4 | What one scout is asked for. writes: the `writes` param of scouts.start, left out of the params when undefined. length:… | `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:32-36` |
| [`runScoutJobs`](#interface-runScoutJobs) | function | ×4 | ×4 | One scout per job, checked; then one retry per job with missed paths whose scout ended, for those paths only, checked… | `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:112-130` |
| [`MAX_CONCURRENT_SCOUTS`](#interface-MAX_CONCURRENT_SCOUTS) | constant | ×3 | ×2 |  | `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:25` |
| [`ScoutJob`](#interface-ScoutJob) | interface | ×2 | ×2 | The paths one scout is asked for (files or directories); deliveryDirectory: absolute, of the first run. | `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:51-54` |
| [`awaitScout`](#interface-awaitScout) | function | ×2 | ×2 | The run of a scout started earlier, once it ended or SCOUT_TIME_LIMIT_MS from now is over. | `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:133-135` |
| [`mapWithConcurrency`](#interface-mapWithConcurrency) | function | ×2 | ×2 | `transform` over `items` with at most `concurrency` calls open at once; results in item order. | `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:248-264` |
| [`JobOutcome`](#interface-JobOutcome) | interface | ×0 | ×0 | written and missed together are the job's paths, in their order; scoutRuns: the first run, then the retry if one was… | `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:57-61` |
| [`SCOUT_TIME_LIMIT_MS`](#interface-SCOUT_TIME_LIMIT_MS) | constant | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:26` |

<a id="interface-ScoutPass"></a>

**`ScoutPass`** · `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:39-48` · interface · ×4 files · ×4 uses

```ts
export interface ScoutPass
```

What a pass supplies to run its scouts.

<a id="interface-ScoutRequest"></a>

**`ScoutRequest`** · `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:32-36` · interface · ×4 files · ×4 uses

```ts
export interface ScoutRequest
```

What one scout is asked for. writes: the `writes` param of scouts.start, left out of the params when undefined. length: of the report, default brief.

<a id="interface-runScoutJobs"></a>

**`runScoutJobs`** · `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:112-130` · function · ×4 files · ×4 uses

```ts
export async function runScoutJobs(pass: ScoutPass, jobs: readonly ScoutJob[]): Promise<JobOutcome[]>
```

One scout per job, checked; then one retry per job with missed paths whose scout ended, for those paths only, checked again. Outcomes in job order.

<a id="interface-MAX_CONCURRENT_SCOUTS"></a>

**`MAX_CONCURRENT_SCOUTS`** · `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:25` · constant · ×3 files · ×2 uses

```ts
export const MAX_CONCURRENT_SCOUTS
```

<a id="interface-ScoutJob"></a>

**`ScoutJob`** · `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:51-54` · interface · ×2 files · ×2 uses

```ts
export interface ScoutJob
```

The paths one scout is asked for (files or directories); deliveryDirectory: absolute, of the first run.

<a id="interface-awaitScout"></a>

**`awaitScout`** · `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:133-135` · function · ×2 files · ×2 uses

```ts
export function awaitScout(factoryCommand: string, scoutId: string): Promise<ScoutRun>
```

The run of a scout started earlier, once it ended or SCOUT_TIME_LIMIT_MS from now is over.

<a id="interface-mapWithConcurrency"></a>

**`mapWithConcurrency`** · `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:248-264` · function · ×2 files · ×2 uses

```ts
export async function mapWithConcurrency<Item, Result>(
  items: readonly Item[],
  concurrency: number,
  transform: (item: Item) => Promise<Result>,
): Promise<Result[]>
```

`transform` over `items` with at most `concurrency` calls open at once; results in item order.

<a id="interface-JobOutcome"></a>

**`JobOutcome`** · `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:57-61` · interface · ×0 files · ×0 uses

```ts
export interface JobOutcome
```

written and missed together are the job's paths, in their order; scoutRuns: the first run, then the retry if one was made.

<a id="interface-SCOUT_TIME_LIMIT_MS"></a>

**`SCOUT_TIME_LIMIT_MS`** · `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:26` · constant · ×0 files · ×0 uses

```ts
export const SCOUT_TIME_LIMIT_MS
```
