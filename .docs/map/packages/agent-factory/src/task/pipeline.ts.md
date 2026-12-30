# `packages/agent-factory/src/task/pipeline.ts`

Decides what follows a coder's turn: gates, change checks, feedback round, review or merge.

After each coder turn the factory checks the change and either sends the coder back with feedback or lets the task move on. This file holds that decision flow with every git and merge step handed in from outside; it calls the gate runner itself, on a checkout and command runner handed in, and answers log entries for the caller to record.

Consumes:
- Injected steps for gates' checkout, diff, merge, the changed code files without a header comment and wave facts
- The task's snapshot: round, rounds used, conflict rounds in a row, whether a map round happened, and settings such as `maxRounds` and the lane

Provides:
- The entries of a finished round, a merge or a reviewer's verdict, and whether the coder runs again
- A passed round rests in `reviewing` for a wave's task and in `merging` for any other

Invariants:
- A round never merges by itself: the caller starts the merge once it knows the run was not aborted
- A broken environment (exit code 75) ends `blocked` without feedback, since the coder cannot fix it
- Conflict and map rounds are not charged against `maxRounds`; conflict rounds have their own limit in a row, a map round happens once per task

Facts:
- The checks run in a fixed order: open rebase, gates, empty change, protected paths, named test files, missing headers; the first problem opens the next round
- The header step is called on every round that gets that far, also after the map round, because the host's step also confirms notes carried by moved files
- A header step that fails asks for no header: it is printed to stderr and the round goes on
- Stale notes and overviews never open a round
- A fast-lane task runs no gates in its rounds, only at its merge
- An empty change ends `done` only if the main checkout is unchanged since the task's start; otherwise it ends `blocked` with the changed paths; a conflict task's empty change goes on to its merge, whose commit records the conflicting commit as merged
- Test-file and map checks are skipped once the task has merged, as a follow-up run diffs against the merged base
- A user message the host reports as queued takes priority over review and merge and opens a round of its own
- A failed `after_merge` hook still ends `done`, as the merge cannot be undone
- Minor review findings never open a round

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/config.ts`](../base/config.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/findings.ts`](findings.ts.md)
- [`packages/agent-factory/src/task/gates.ts`](gates.ts.md)
- [`packages/agent-factory/src/task/merge.ts`](merge.ts.md)
- [`packages/agent-factory/src/task/state.ts`](state.ts.md)

## Imported by

- [`packages/agent-factory/src/pi/task-session.ts`](../pi/task-session.ts.md)
- [`packages/agent-factory/src/task/ops.ts`](ops.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](thread-task.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`messageRoundDrafts`](#interface-messageRoundDrafts) | function | ×3 | ×3 | The round a queued message gets after round `round` ended. That message starts a coder turn right after the boundary,… | `packages/agent-factory/src/task/pipeline.ts:70-72` |
| [`PipelineSteps`](#interface-PipelineSteps) | interface | ×1 | ×1 |  | `packages/agent-factory/src/task/pipeline.ts:24-53` |
| [`RoundResult`](#interface-RoundResult) | interface | ×1 | ×2 |  | `packages/agent-factory/src/task/pipeline.ts:55-59` |
| [`reviewedDrafts`](#interface-reviewedDrafts) | function | ×1 | ×1 | The entries of the wave reviewer's verdict on a task resting `reviewing` in the snapshot's round (`/factory reviewed`):… | `packages/agent-factory/src/task/pipeline.ts:204-216` |
| [`runMerge`](#interface-runMerge) | function | ×1 | ×1 | The entries after `merging`: the merge gates, the merge and the state it ends in. | `packages/agent-factory/src/task/pipeline.ts:93-126` |
| [`runRound`](#interface-runRound) | function | ×1 | ×1 | Everything after a coder turn: hooks, gates, protected paths, named test files, missing headers, then `reviewing` in a… | `packages/agent-factory/src/task/pipeline.ts:129-195` |

<a id="interface-messageRoundDrafts"></a>

**`messageRoundDrafts`** · `packages/agent-factory/src/task/pipeline.ts:70-72` · function · ×3 files · ×3 uses

```ts
export function messageRoundDrafts(round: number): Draft[]
```

The round a queued message gets after round `round` ended. That message starts a coder turn right after the
boundary, with no `before_agent_start`.

<a id="interface-PipelineSteps"></a>

**`PipelineSteps`** · `packages/agent-factory/src/task/pipeline.ts:24-53` · interface · ×1 files · ×1 uses

```ts
export interface PipelineSteps
```

<a id="interface-RoundResult"></a>

**`RoundResult`** · `packages/agent-factory/src/task/pipeline.ts:55-59` · interface · ×1 files · ×2 uses

```ts
export interface RoundResult
```

<a id="interface-reviewedDrafts"></a>

**`reviewedDrafts`** · `packages/agent-factory/src/task/pipeline.ts:204-216` · function · ×1 files · ×1 uses

```ts
export function reviewedDrafts(snapshot: Snapshot, review: RecordedReview | null): RoundResult
```

The entries of the wave reviewer's verdict on a task resting `reviewing` in the snapshot's round (`/factory
reviewed`): the `factory-review` entry, then `merging` when it approves; with a rejecting finding the next
round and its feedback (only those findings), or `blocked`, `max_rounds: review`, when the run's rounds are used up;
`blocked`, `review_<status>` and why the run failed, when the reviewer gave no verdict. `review` null: a task without a review of its own,
its turn to merge.

<a id="interface-runMerge"></a>

**`runMerge`** · `packages/agent-factory/src/task/pipeline.ts:93-126` · function · ×1 files · ×1 uses

```ts
export async function runMerge(snapshot: Snapshot, config: FactoryConfig, steps: PipelineSteps): Promise<Draft[]>
```

The entries after `merging`: the merge gates, the merge and the state it ends in.

<a id="interface-runRound"></a>

**`runRound`** · `packages/agent-factory/src/task/pipeline.ts:129-195` · function · ×1 files · ×1 uses

```ts
export async function runRound(snapshot: Snapshot, steps: PipelineSteps): Promise<RoundResult>
```

Everything after a coder turn: hooks, gates, protected paths, named test files, missing headers, then `reviewing` in a wave, else `merging`.
