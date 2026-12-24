# `packages/memory-store/ts/repo_map/populate/scout-rounds.ts`

Starts scouts (read-only agents) through the factory, awaits and checks them, and retries once what they missed.

The passes of a populate run and the check of the map share this engine. Each supplies how to prepare a scout's material and how to check the result; the engine handles calls, waiting, concurrency, failures and the retry. A scout started by an earlier run can also be awaited by its id.

Consumes:
- The factory command's scouts.start and scouts.get calls: parameters as JSON on stdin, one JSON answer on stdout
- A pass that prepares the material and tells which paths are still missing

Provides:
- Per job the written and missed paths and one or two scout runs, in job order
- The run of a scout started earlier, awaited with the same one-hour limit
- A bounded parallel map, with which a caller that awaits several earlier scouts keeps the limit of four
- The pass learns a scout's id before the engine waits for it, and gets every run, with its report, when it checks
- Each run says whether its scout may still be working, so a caller need not read the failure text

Invariants:
- Within one round at most four scouts are awaited at once: one queued inside the factory would use up its time limit before it ran
- A failed scout run does not stop the others, and its job is still checked, since it may have written part of its work
- A job whose scout may still run gets no retry: the factory offers no command that cancels a single scout, and two must not write the same paths
- Retries start after all first runs were checked, and ask for the missed paths alone
- All material of a round is prepared before its first scout starts, so a preparation error costs no scout of that round

Facts:
- Awaiting an earlier scout by its id applies no concurrency limit of its own: the caller has to
- One waiting scouts.get answers after at most 15 minutes, also for a scout that still runs, so it is repeated
- The time limit is checked between two waits, never during one, so a scout can overrun it by one wait
- A failed scouts.get call counts as a scout that may still run, except when the factory answers not_found: that scout is gone and its job may be retried
- A missed path decides on the retry, not a failure: a failed scout that wrote everything is not retried, a successful one that skipped a path is
- The list of directories a scout may write is sent only when the pass gives one
- An error in the check itself or in the started hook is not caught and ends the pass

## Directory

- [`packages/memory-store/ts/repo_map/populate/`](../populate.md)

## Imports

- [`packages/memory-store/ts/repo_map/populate/types.ts`](types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/checks/check-pass.ts`](../checks/check-pass.ts.md)
- [`packages/memory-store/ts/repo_map/explore/decoupling-pass.ts`](../explore/decoupling-pass.ts.md)
- [`packages/memory-store/ts/repo_map/explore/judge-pass.ts`](../explore/judge-pass.ts.md)
- [`packages/memory-store/ts/repo_map/explore/recorded-jobs.ts`](../explore/recorded-jobs.ts.md)
- [`packages/memory-store/ts/repo_map/explore/types.ts`](../explore/types.ts.md)
- [`packages/memory-store/ts/repo_map/explore/workflow-pass.ts`](../explore/workflow-pass.ts.md)
- [`packages/memory-store/ts/repo_map/populate/fan-out.ts`](fan-out.ts.md)
- [`packages/memory-store/ts/repo_map/populate/overview-pass.ts`](overview-pass.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ScoutPass`](#interface-ScoutPass) | interface | ×4 | ×4 | What a pass supplies to run its scouts. | `packages/memory-store/ts/repo_map/populate/scout-rounds.ts:40-49` |
| [`ScoutRequest`](#interface-ScoutRequest) | interface | ×4 | ×4 | What one scout is asked for. writes: the `writes` param of scouts.start, left out of the params when undefined. length:… | `packages/memory-store/ts/repo_map/populate/scout-rounds.ts:33-37` |
| [`runScoutJobs`](#interface-runScoutJobs) | function | ×4 | ×4 | One scout per job, checked; then one retry per job with missed paths whose scout ended, for those paths only, checked… | `packages/memory-store/ts/repo_map/populate/scout-rounds.ts:113-131` |
| [`MAX_CONCURRENT_SCOUTS`](#interface-MAX_CONCURRENT_SCOUTS) | constant | ×3 | ×2 |  | `packages/memory-store/ts/repo_map/populate/scout-rounds.ts:26` |
| [`ScoutJob`](#interface-ScoutJob) | interface | ×2 | ×2 | The paths one scout is asked for (files or directories); deliveryDirectory: absolute, of the first run. | `packages/memory-store/ts/repo_map/populate/scout-rounds.ts:52-55` |
| [`awaitScout`](#interface-awaitScout) | function | ×2 | ×2 | The run of a scout started earlier, once it ended or SCOUT_TIME_LIMIT_MS from now is over. | `packages/memory-store/ts/repo_map/populate/scout-rounds.ts:134-136` |
| [`mapWithConcurrency`](#interface-mapWithConcurrency) | function | ×2 | ×2 | `transform` over `items` with at most `concurrency` calls open at once; results in item order. | `packages/memory-store/ts/repo_map/populate/scout-rounds.ts:249-265` |
| [`JobOutcome`](#interface-JobOutcome) | interface | ×0 | ×0 | written and missed together are the job's paths, in their order; scoutRuns: the first run, then the retry if one was… | `packages/memory-store/ts/repo_map/populate/scout-rounds.ts:58-62` |
| [`SCOUT_TIME_LIMIT_MS`](#interface-SCOUT_TIME_LIMIT_MS) | constant | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/populate/scout-rounds.ts:27` |

<a id="interface-ScoutPass"></a>

**`ScoutPass`** · `packages/memory-store/ts/repo_map/populate/scout-rounds.ts:40-49` · interface · ×4 files · ×4 uses

```ts
export interface ScoutPass
```

What a pass supplies to run its scouts.

<a id="interface-ScoutRequest"></a>

**`ScoutRequest`** · `packages/memory-store/ts/repo_map/populate/scout-rounds.ts:33-37` · interface · ×4 files · ×4 uses

```ts
export interface ScoutRequest
```

What one scout is asked for. writes: the `writes` param of scouts.start, left out of the params when undefined. length: of the report, default brief.

<a id="interface-runScoutJobs"></a>

**`runScoutJobs`** · `packages/memory-store/ts/repo_map/populate/scout-rounds.ts:113-131` · function · ×4 files · ×4 uses

```ts
export async function runScoutJobs(pass: ScoutPass, jobs: readonly ScoutJob[]): Promise<JobOutcome[]>
```

One scout per job, checked; then one retry per job with missed paths whose scout ended, for those paths only, checked again. Outcomes in job order.

<a id="interface-MAX_CONCURRENT_SCOUTS"></a>

**`MAX_CONCURRENT_SCOUTS`** · `packages/memory-store/ts/repo_map/populate/scout-rounds.ts:26` · constant · ×3 files · ×2 uses

```ts
export const MAX_CONCURRENT_SCOUTS
```

<a id="interface-ScoutJob"></a>

**`ScoutJob`** · `packages/memory-store/ts/repo_map/populate/scout-rounds.ts:52-55` · interface · ×2 files · ×2 uses

```ts
export interface ScoutJob
```

The paths one scout is asked for (files or directories); deliveryDirectory: absolute, of the first run.

<a id="interface-awaitScout"></a>

**`awaitScout`** · `packages/memory-store/ts/repo_map/populate/scout-rounds.ts:134-136` · function · ×2 files · ×2 uses

```ts
export function awaitScout(factoryCommand: string, scoutId: string): Promise<ScoutRun>
```

The run of a scout started earlier, once it ended or SCOUT_TIME_LIMIT_MS from now is over.

<a id="interface-mapWithConcurrency"></a>

**`mapWithConcurrency`** · `packages/memory-store/ts/repo_map/populate/scout-rounds.ts:249-265` · function · ×2 files · ×2 uses

```ts
export async function mapWithConcurrency<Item, Result>(
  items: readonly Item[],
  concurrency: number,
  transform: (item: Item) => Promise<Result>,
): Promise<Result[]>
```

`transform` over `items` with at most `concurrency` calls open at once; results in item order.

<a id="interface-JobOutcome"></a>

**`JobOutcome`** · `packages/memory-store/ts/repo_map/populate/scout-rounds.ts:58-62` · interface · ×0 files · ×0 uses

```ts
export interface JobOutcome
```

written and missed together are the job's paths, in their order; scoutRuns: the first run, then the retry if one was made.

<a id="interface-SCOUT_TIME_LIMIT_MS"></a>

**`SCOUT_TIME_LIMIT_MS`** · `packages/memory-store/ts/repo_map/populate/scout-rounds.ts:27` · constant · ×0 files · ×0 uses

```ts
export const SCOUT_TIME_LIMIT_MS
```
