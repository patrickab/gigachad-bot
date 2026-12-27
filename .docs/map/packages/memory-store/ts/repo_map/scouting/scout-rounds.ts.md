# `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts`

Starts the factory's scouts for a pass, waits for them, checks what each did and retries missed work once.

A scout is a read-only agent run through the factory command. The notes, overviews, check and exploring passes all run theirs here and supply what a scout is asked and how its work is checked.

Consumes:
- The factory command's --call interface: JSON params on stdin, one JSON answer on stdout
- A pass: it prepares the request and says which paths were missed

Provides:
- Per job the written and missed paths and every scout run with report and cost
- Waiting for a scout started earlier, and a concurrency-limited map

Invariants:
- At most 4 scouts run at once, so none spends its time limit queued in the factory
- A job whose scout may still run gets no retry, since two scouts must not write the same paths
- A failed run does not abort the others; its job is checked like any other
- Every job of a round is prepared before the round's first scout starts

Facts:
- The time limit is 60 minutes per scout; a wait is repeated until the scout ends
- A wait answered not_found is final: the scout runs no more
- An explainer's params name the repository alone, without length or writes
- The spawn passes env: process.env so that a PATH changed at run time finds the command

## Directory

- [`packages/memory-store/ts/repo_map/scouting/`](../scouting.md)

## Imports

- [`packages/memory-store/ts/repo_map/scouting/types.ts`](types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/checks/check-pass.ts`](../checks/check-pass.ts.md)
- [`packages/memory-store/ts/repo_map/explore/decoupling-pass.ts`](../explore/decoupling-pass.ts.md)
- [`packages/memory-store/ts/repo_map/explore/recorded-jobs.ts`](../explore/recorded-jobs.ts.md)
- [`packages/memory-store/ts/repo_map/explore/types.ts`](../explore/types.ts.md)
- [`packages/memory-store/ts/repo_map/explore/workflow-pass.ts`](../explore/workflow-pass.ts.md)
- [`packages/memory-store/ts/repo_map/populate/fan-out.ts`](../populate/fan-out.ts.md)
- [`packages/memory-store/ts/repo_map/populate/overview-pass.ts`](../populate/overview-pass.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ScoutPass`](#interface-ScoutPass) | interface | ×4 | ×4 | What a pass supplies to run its scouts. | `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:41-50` |
| [`runScoutJobs`](#interface-runScoutJobs) | function | ×4 | ×4 | One scout per job, checked; then one retry per job with missed paths whose scout ended, for those paths only, checked… | `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:118-136` |
| [`MAX_CONCURRENT_SCOUTS`](#interface-MAX_CONCURRENT_SCOUTS) | constant | ×3 | ×2 |  | `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:26` |
| [`ScoutRequest`](#interface-ScoutRequest) | interface | ×3 | ×3 | What one scout is asked for. concern: its task. role: its type, default scout. writes and length (of the report,… | `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:33-38` |
| [`ScoutJob`](#interface-ScoutJob) | interface | ×2 | ×2 | The paths one scout is asked for (files or directories); deliveryDirectory: absolute, of the first run. | `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:53-56` |
| [`awaitScout`](#interface-awaitScout) | function | ×2 | ×2 | The run of a scout started earlier, once it ended or SCOUT_TIME_LIMIT_MS from now is over. | `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:139-141` |
| [`mapWithConcurrency`](#interface-mapWithConcurrency) | function | ×2 | ×2 | `transform` over `items` with at most `concurrency` calls open at once; results in item order. | `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:257-273` |
| [`JobOutcome`](#interface-JobOutcome) | interface | ×0 | ×0 | written and missed together are the job's paths, in their order; scoutRuns: the first run, then the retry if one was… | `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:59-63` |
| [`SCOUT_TIME_LIMIT_MS`](#interface-SCOUT_TIME_LIMIT_MS) | constant | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:27` |

<a id="interface-ScoutPass"></a>

**`ScoutPass`** · `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:41-50` · interface · ×4 files · ×4 uses

```ts
export interface ScoutPass
```

What a pass supplies to run its scouts.

<a id="interface-runScoutJobs"></a>

**`runScoutJobs`** · `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:118-136` · function · ×4 files · ×4 uses

```ts
export async function runScoutJobs(pass: ScoutPass, jobs: readonly ScoutJob[]): Promise<JobOutcome[]>
```

One scout per job, checked; then one retry per job with missed paths whose scout ended, for those paths only, checked again. Outcomes in job order.

<a id="interface-MAX_CONCURRENT_SCOUTS"></a>

**`MAX_CONCURRENT_SCOUTS`** · `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:26` · constant · ×3 files · ×2 uses

```ts
export const MAX_CONCURRENT_SCOUTS
```

<a id="interface-ScoutRequest"></a>

**`ScoutRequest`** · `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:33-38` · interface · ×3 files · ×3 uses

```ts
export interface ScoutRequest
```

What one scout is asked for. concern: its task. role: its type, default scout. writes and length (of the report, default brief): of a scout only.

<a id="interface-ScoutJob"></a>

**`ScoutJob`** · `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:53-56` · interface · ×2 files · ×2 uses

```ts
export interface ScoutJob
```

The paths one scout is asked for (files or directories); deliveryDirectory: absolute, of the first run.

<a id="interface-awaitScout"></a>

**`awaitScout`** · `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:139-141` · function · ×2 files · ×2 uses

```ts
export function awaitScout(factoryCommand: string, scoutId: string): Promise<ScoutRun>
```

The run of a scout started earlier, once it ended or SCOUT_TIME_LIMIT_MS from now is over.

<a id="interface-mapWithConcurrency"></a>

**`mapWithConcurrency`** · `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:257-273` · function · ×2 files · ×2 uses

```ts
export async function mapWithConcurrency<Item, Result>(
  items: readonly Item[],
  concurrency: number,
  transform: (item: Item) => Promise<Result>,
): Promise<Result[]>
```

`transform` over `items` with at most `concurrency` calls open at once; results in item order.

<a id="interface-JobOutcome"></a>

**`JobOutcome`** · `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:59-63` · interface · ×0 files · ×0 uses

```ts
export interface JobOutcome
```

written and missed together are the job's paths, in their order; scoutRuns: the first run, then the retry if one was made.

<a id="interface-SCOUT_TIME_LIMIT_MS"></a>

**`SCOUT_TIME_LIMIT_MS`** · `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:27` · constant · ×0 files · ×0 uses

```ts
export const SCOUT_TIME_LIMIT_MS
```
