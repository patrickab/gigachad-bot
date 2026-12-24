# `packages/agent-factory/src/task/pipeline.ts`

Control flow of one task round after a coder turn: gates, map gaps, review hand-off, merge gates, next round or block.

Pure control flow over injected steps. Every extra round, whatever its trigger (gates, review, map, message), is charged against the task's maxRounds; a task that needs another round with none left is blocked as `max_rounds: <trigger>`.

Consumes:
- PipelineSteps (gates, merge, reviews) injected by task/ops.ts
- task/state.ts snapshot and roundsUsed

Provides:
- runRound, runMerge, reviewedDrafts, commitAnswerDrafts, messageRoundDrafts

Invariants:
- A `map` round costs one of maxRounds like a gates or review round; conflict rounds are exempt until CONFLICT_TASKS in a row
- runMerge on a gate failure after rebase starts a `gates` round charged against maxRounds

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/config.ts`](../base/config.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/commitmsg.ts`](commitmsg.ts.md)
- [`packages/agent-factory/src/task/gates.ts`](gates.ts.md)
- [`packages/agent-factory/src/task/map-gaps.ts`](map-gaps.ts.md)
- [`packages/agent-factory/src/task/merge.ts`](merge.ts.md)
- [`packages/agent-factory/src/task/state.ts`](state.ts.md)

## Imported by

- [`packages/agent-factory/src/task/ops.ts`](ops.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PipelineSteps`](#interface-PipelineSteps) | interface | ×1 | ×1 |  | `packages/agent-factory/src/task/pipeline.ts:24-51` |
| [`RoundResult`](#interface-RoundResult) | interface | ×1 | ×2 |  | `packages/agent-factory/src/task/pipeline.ts:53-59` |
| [`commitAnswerDrafts`](#interface-commitAnswerDrafts) | function | ×1 | ×1 | The entries after the coder answered the commit message ask of a round that passed into `passedInto`: the message (the… | `packages/agent-factory/src/task/pipeline.ts:69-73` |
| [`messageRoundDrafts`](#interface-messageRoundDrafts) | function | ×1 | ×1 | The round a queued message gets after round `round` ended. That message starts a coder turn right after the boundary,… | `packages/agent-factory/src/task/pipeline.ts:84-86` |
| [`reviewedDrafts`](#interface-reviewedDrafts) | function | ×1 | ×1 | The entries of the wave reviewer's verdict on a task resting `reviewing` in the snapshot's round (`/factory reviewed`):… | `packages/agent-factory/src/task/pipeline.ts:224-232` |
| [`runMerge`](#interface-runMerge) | function | ×1 | ×1 | The entries after `merging`: the merge gates, the merge and the state it ends in. | `packages/agent-factory/src/task/pipeline.ts:106-142` |
| [`runRound`](#interface-runRound) | function | ×1 | ×1 | Everything after a coder turn: hooks, gates, protected paths, named test files, map gaps, then `reviewing` in a wave,… | `packages/agent-factory/src/task/pipeline.ts:145-215` |
| [`commitAskDraft`](#interface-commitAskDraft) | function | ×0 | ×0 |  | `packages/agent-factory/src/task/pipeline.ts:61-63` |

<a id="interface-PipelineSteps"></a>

**`PipelineSteps`** · `packages/agent-factory/src/task/pipeline.ts:24-51` · interface · ×1 files · ×1 uses

```ts
export interface PipelineSteps
```

<a id="interface-RoundResult"></a>

**`RoundResult`** · `packages/agent-factory/src/task/pipeline.ts:53-59` · interface · ×1 files · ×2 uses

```ts
export interface RoundResult
```

<a id="interface-commitAnswerDrafts"></a>

**`commitAnswerDrafts`** · `packages/agent-factory/src/task/pipeline.ts:69-73` · function · ×1 files · ×1 uses

```ts
export function commitAnswerDrafts(snapshot: Snapshot, answer: string, passedInto: State, pendingMessages: boolean): RoundResult
```

The entries after the coder answered the commit message ask of a round that passed into `passedInto`: the message
(the task title when the answer is not a valid one) and that state, or a message round when a user message is queued.

<a id="interface-messageRoundDrafts"></a>

**`messageRoundDrafts`** · `packages/agent-factory/src/task/pipeline.ts:84-86` · function · ×1 files · ×1 uses

```ts
export function messageRoundDrafts(round: number): Draft[]
```

The round a queued message gets after round `round` ended. That message starts a coder turn right after the
boundary, with no `before_agent_start`.

<a id="interface-reviewedDrafts"></a>

**`reviewedDrafts`** · `packages/agent-factory/src/task/pipeline.ts:224-232` · function · ×1 files · ×1 uses

```ts
export function reviewedDrafts(snapshot: Snapshot, review: ReviewData | null): RoundResult
```

The entries of the wave reviewer's verdict on a task resting `reviewing` in the snapshot's round (`/factory
reviewed`): the `factory-review` entry, then `merging` when it approves; with a blocker or major finding the next
round and its feedback (only those findings), or `blocked`, `max_rounds: review`, when the run's rounds are used up;
`blocked`, `review_<status>`, when the reviewer gave no verdict. `review` null: a task without a review of its own,
its turn to merge.

<a id="interface-runMerge"></a>

**`runMerge`** · `packages/agent-factory/src/task/pipeline.ts:106-142` · function · ×1 files · ×1 uses

```ts
export async function runMerge(snapshot: Snapshot, config: FactoryConfig, steps: PipelineSteps): Promise<Draft[]>
```

The entries after `merging`: the merge gates, the merge and the state it ends in.

<a id="interface-runRound"></a>

**`runRound`** · `packages/agent-factory/src/task/pipeline.ts:145-215` · function · ×1 files · ×1 uses

```ts
export async function runRound(snapshot: Snapshot, steps: PipelineSteps): Promise<RoundResult>
```

Everything after a coder turn: hooks, gates, protected paths, named test files, map gaps, then `reviewing` in a wave, else `merging`.

<a id="interface-commitAskDraft"></a>

**`commitAskDraft`** · `packages/agent-factory/src/task/pipeline.ts:61-63` · function · ×0 files · ×0 uses

```ts
export function commitAskDraft(round: number): CommitAskDraft
```
