# `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts`

Starts the factory's scouts for a pass, waits for them, checks what each did and retries missed work once.

A scout is a read-only agent run through the factory command. The notes, overviews, check and exploring passes all run theirs here and supply what a scout is asked and how its work is checked.

Consumes:
- The factory command's --call interface: JSON params on stdin, one JSON answer on stdout
- The factory's listing `actions scouts.start --json`, to learn whether a start takes the name of an answer contract
- A pass: it prepares the request, with the contract of a typed answer where it wants one, and says which paths were missed

Provides:
- Per job the written and missed paths and every scout run with report, typed answer and cost
- A request for the same answer as a JSON block of the report when the factory is older and takes no `answer`
- Waiting for a scout started earlier, and a concurrency-limited map

Invariants:
- At most 4 scouts run at once, so none spends its time limit queued in the factory
- A job whose scout may still run (time limit over or failed wait) gets no retry, since the factory cannot cancel a scout and two must not write the same paths
- A failed run does not abort the others; its job is checked like any other
- Every job of a round is prepared before the round's first scout starts
- A request's task says nothing on the form of a typed answer: the engine adds the JSON-block rules itself where needed

Facts:
- A scout's report is `brief` unless its request names a length; the JSON-block fallback raises a scout's to `full`, since the report then carries the answer
- An explainer's request can carry no writes or length, also in the fallback: its start names the repository alone
- The listing is asked at most once per run of jobs and only when a request names a contract; a failed or unparsable listing counts as an older factory
- The time limit is 60 minutes per scout; `scouts.get` with `wait` returns after at most 15 minutes, also for a running scout, so it is repeated until the scout ends
- A wait answered not_found is final: the scout runs no more
- The spawn passes env: process.env so that a PATH changed at run time finds the command
- Retries start after every first run was checked and deliver into `<deliveryDirectory>-retry`

## Directory

- [`packages/memory-store/ts/repo_map/scouting/`](../scouting.md)

## Imports

- [`packages/memory-store/ts/plugin-kit.ts`](../../plugin-kit.ts.md)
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
| [`ScoutPass`](#interface-ScoutPass) | interface | ×4 | ×4 | What a pass supplies to run its scouts. | `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:29-38` |
| [`runScoutJobs`](#interface-runScoutJobs) | function | ×4 | ×4 | One scout per job; a job with missed paths whose scout has ended gets one retry for those paths. A failed scout does… | `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:114-135` |
| [`MAX_CONCURRENT_SCOUTS`](#interface-MAX_CONCURRENT_SCOUTS) | constant | ×3 | ×2 | A scout queued inside the factory would use up its time limit before it ran | `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:11` |
| [`ScoutRequest`](#interface-ScoutRequest) | type | ×3 | ×3 | What one scout is asked for. `task` says nothing of the form of a typed answer, `answer` is that answer's contract,… | `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:23-26` |
| [`ScoutJob`](#interface-ScoutJob) | interface | ×2 | ×2 |  | `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:40-45` |
| [`awaitScout`](#interface-awaitScout) | function | ×2 | ×2 | Waits for a scout started earlier, at most SCOUT_TIME_LIMIT_MS from now. | `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:138-140` |
| [`mapWithConcurrency`](#interface-mapWithConcurrency) | function | ×2 | ×2 | Results in item order. | `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:281-297` |
| [`JobOutcome`](#interface-JobOutcome) | interface | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:47-52` |
| [`SCOUT_TIME_LIMIT_MS`](#interface-SCOUT_TIME_LIMIT_MS) | constant | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:12` |

<a id="interface-ScoutPass"></a>

**`ScoutPass`** · `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:29-38` · interface · ×4 files · ×4 uses

```ts
export interface ScoutPass
```

What a pass supplies to run its scouts.

<a id="interface-runScoutJobs"></a>

**`runScoutJobs`** · `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:114-135` · function · ×4 files · ×4 uses

```ts
export async function runScoutJobs(pass: ScoutPass, jobs: readonly ScoutJob[]): Promise<JobOutcome[]>
```

One scout per job; a job with missed paths whose scout has ended gets one retry for those paths. A failed scout does
not stop the others. Outcomes in job order.

<a id="interface-MAX_CONCURRENT_SCOUTS"></a>

**`MAX_CONCURRENT_SCOUTS`** · `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:11` · constant · ×3 files · ×2 uses

```ts
export const MAX_CONCURRENT_SCOUTS
```

A scout queued inside the factory would use up its time limit before it ran

<a id="interface-ScoutRequest"></a>

**`ScoutRequest`** · `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:23-26` · type · ×3 files · ×3 uses

```ts
export type ScoutRequest
```

What one scout is asked for. `task` says nothing of the form of a typed answer, `answer` is that answer's contract,
default none; `length` is that of its report, default "brief".

<a id="interface-ScoutJob"></a>

**`ScoutJob`** · `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:40-45` · interface · ×2 files · ×2 uses

```ts
export interface ScoutJob
```

<a id="interface-awaitScout"></a>

**`awaitScout`** · `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:138-140` · function · ×2 files · ×2 uses

```ts
export function awaitScout(factoryCommand: string, scoutId: string): Promise<ScoutRun>
```

Waits for a scout started earlier, at most SCOUT_TIME_LIMIT_MS from now.

<a id="interface-mapWithConcurrency"></a>

**`mapWithConcurrency`** · `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:281-297` · function · ×2 files · ×2 uses

```ts
export async function mapWithConcurrency<Item, Result>(
  items: readonly Item[],
  concurrency: number,
  transform: (item: Item) => Promise<Result>,
): Promise<Result[]>
```

Results in item order.

<a id="interface-JobOutcome"></a>

**`JobOutcome`** · `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:47-52` · interface · ×0 files · ×0 uses

```ts
export interface JobOutcome
```

<a id="interface-SCOUT_TIME_LIMIT_MS"></a>

**`SCOUT_TIME_LIMIT_MS`** · `packages/memory-store/ts/repo_map/scouting/scout-rounds.ts:12` · constant · ×0 files · ×0 uses

```ts
export const SCOUT_TIME_LIMIT_MS
```
