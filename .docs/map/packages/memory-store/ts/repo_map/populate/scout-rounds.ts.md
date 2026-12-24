# `packages/memory-store/ts/repo_map/populate/scout-rounds.ts`

Starts scouts (read-only agents) through the factory, checks their work and retries once what they missed.

Both halves of a populate run, notes and overviews, share this engine. Each supplies how to prepare a scout's material and how to check the result; the engine handles calls, concurrency, failures and the retry.

Consumes:
- The factory command's scouts.start call: parameters as JSON on stdin, one JSON answer on stdout
- A pass that prepares the material and tells which paths are still missing

Provides:
- Per job the written and missed paths and one or two scout runs, in job order

Invariants:
- At most four factory calls are open at once: the factory's 15-minute wait counts from the call, so a call queued there could time out before its scout ran
- A failed scout never stops the others, and its job is still checked, since it may have written part of its work
- Retries start only after every first run was checked, and ask only for the missed paths
- All material of a round is prepared before its first scout starts, so a preparation error costs no scout

Facts:
- A missed path decides on the retry, not a failure: a failed scout that wrote everything is not retried, a successful one that skipped a path is
- The list of directories a scout may write is sent only when the pass gives one
- An error in the check itself is not caught and ends the pass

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
