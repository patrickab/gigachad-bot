# `packages/agent-factory/src/wave/wave-tasks.ts`

Decides which tasks of a wave may start or are finished, whether the wave stands still, and validates added tasks.

Tasks of a wave (a group of coding tasks sharing one branch) can wait for each other; the rules for that order live here as pure functions, so the runner, the views, the wave declaration and later changes judge alike. It is also the one place that decides a standstill: a building wave of which nothing runs or can start and nobody was asked.

Consumes:
- The wave's folded state and its tasks' states, handed in by the caller
- For a standstill also the views of the started tasks and whether the orchestrator's own question is open
- The one rule of whether a review counts as an approval, the orchestrator's rulings on disputed findings included

Provides:
- A pending task may start once every task it waits for, directly or through others, is done or has passed (its own review, or its round when it has none); those that passed need not be merged yet
- Whether the wave stands still, with its cause, the tasks concerned, since when, the reason in words and what helps
- Which conflict of the wave is open: its task is neither done nor cancelled
- Validated specs with unique keys, no waiting cycle, conventional titles and a fresh task id each
- The one check of a task's files value (an array of non-empty paths, which may be empty), for declared and changed tasks
- A refusal of tasks whose declared files overlap without one waiting for the other; a task without a files list is not checked
- The one rule of which tasks are open (neither done nor cancelled), which the callers of the overlap check filter by
- The order left to a task when a pending one it waits for is cancelled: what that one waited for, looking through cancelled tasks

Invariants:
- Reads nothing from disk
- A passed review counts only for the task's current round when rounds are given: an earlier one approved an outdated tree
- A wave is ready for review only when every task is done or cancelled and at least one is done
- A task's model must be a tier, never a concrete model: the wave's settings name those

Facts:
- A task review with verdict `rejected` also passes the task once a ruling waived what rejected it
- What the wave's runner moves on by itself is no standstill: a task stacked on a cancelled one, and one blocked on a lost engine
- A blocked task holds its wave only once its runner is gone; a task that passed its review but waits for its stack does not count as going on
- Tasks that can never start make the standstill's cause only when no started task holds the wave; among holding tasks the earliest cause in the list of causes wins
- Validating specs does not check file overlaps: the caller must run that check over the wave's open tasks and the added ones
- The file overlap check would not end on a cycle: check the graph as it will stand first
- The file overlap check sees no order that runs only through a task left out of its list, such as a cancelled one
- For the overlap check only a path ending in / covers what lies below it
- The scheduling walks tolerate a cycle, which a hand-edited log can hold
- A started task without a known state counts as running; a key no task has counts as cancelled when judging what can never start

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/commitmsg.ts`](../task/commitmsg.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/task/task-shape.ts`](../task/task-shape.ts.md)
- [`packages/agent-factory/src/wave/finding-rulings.ts`](finding-rulings.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)

## Imported by

- [`packages/agent-factory/src/notify/decisions.ts`](../notify/decisions.ts.md)
- [`packages/agent-factory/src/plan/plan-points.ts`](../plan/plan-points.ts.md)
- [`packages/agent-factory/src/plan/plan-standing.ts`](../plan/plan-standing.ts.md)
- [`packages/agent-factory/src/views/brainstorm-answer.ts`](../views/brainstorm-answer.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](review-each.ts.md)
- [`packages/agent-factory/src/wave/wave-build.ts`](wave-build.ts.md)
- [`packages/agent-factory/src/wave/wave-declare.ts`](wave-declare.ts.md)
- [`packages/agent-factory/src/wave/wave-fixes.ts`](wave-fixes.ts.md)
- [`packages/agent-factory/src/wave/wave-review.ts`](wave-review.ts.md)
- [`packages/agent-factory/src/wave/wave-sync.ts`](wave-sync.ts.md)
- [`packages/agent-factory/src/wave/wave-task-start.ts`](wave-task-start.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](wave-task-steps.ts.md)
- [`packages/agent-factory/src/wave/wave-update.ts`](wave-update.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](wave-views.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TaskStates`](#interface-TaskStates) | type | ×5 | ×19 | Task states by wave task key; a key missing or null means no state is known yet. | `packages/agent-factory/src/wave/wave-tasks.ts:20` |
| [`openConflict`](#interface-openConflict) | function | ×5 | ×6 | The conflict whose task is neither done nor cancelled; null: none. | `packages/agent-factory/src/wave/wave-tasks.ts:38-41` |
| [`startsTasks`](#interface-startsTasks) | constant | ×5 | ×7 | Whether the wave starts its tasks now: building, or orchestrating (the orchestrator's tasks start while it writes the… | `packages/agent-factory/src/wave/wave-tasks.ts:44` |
| [`stackOf`](#interface-stackOf) | function | ×4 | ×4 | The stack of the task `key`: the tasks it reaches through `after`, transitively, that are not `done`, predecessors… | `packages/agent-factory/src/wave/wave-tasks.ts:78-94` |
| [`isOpenTask`](#interface-isOpenTask) | function | ×3 | ×3 | Whether the task may still change files: neither `done` nor `cancelled`. | `packages/agent-factory/src/wave/wave-tasks.ts:32-35` |
| [`standstillOf`](#interface-standstillOf) | function | ×3 | ×3 | Whether the wave stands still, and why: it builds, nothing of it runs or can start, and nobody was asked. `views`: its… | `packages/agent-factory/src/wave/wave-tasks.ts:184-214` |
| [`validateTaskSpecs`](#interface-validateTaskSpecs) | function | ×3 | ×5 | Checks task specs a wave adds against the keys it has: an object each, unique key of `[A-Za-z0-9._-]+`, non-empty… | `packages/agent-factory/src/wave/wave-tasks.ts:240-267` |
| [`waveTaskState`](#interface-waveTaskState) | function | ×3 | ×8 | A wave task's state: `pending` before it started (`cancelled` when dropped), `running` once started but before its… | `packages/agent-factory/src/wave/wave-tasks.ts:26-29` |
| [`StandstillJudgement`](#interface-StandstillJudgement) | type | ×2 | ×3 | Why a building wave stands still, without the waves that wait for it. | `packages/agent-factory/src/wave/wave-tasks.ts:152` |
| [`checkFileOverlaps`](#interface-checkFileOverlaps) | function | ×2 | ×3 | Refuses tasks that may change the same file in parallel: two of `tasks` (the wave's open ones, `isOpenTask`) with… | `packages/agent-factory/src/wave/wave-tasks.ts:285-299` |
| [`checkTaskGraph`](#interface-checkTaskGraph) | function | ×2 | ×2 | Checks that the wave's tasks wait only for other tasks of the wave and not in a cycle; a cycle is named from the first… | `packages/agent-factory/src/wave/wave-tasks.ts:305-320` |
| [`readyForReview`](#interface-readyForReview) | function | ×2 | ×4 | Every task, started or pending, is `done` or `cancelled`, and at least one is `done`. | `packages/agent-factory/src/wave/wave-tasks.ts:217-220` |
| [`unreachableKeys`](#interface-unreachableKeys) | function | ×2 | ×2 | The keys of tasks not yet started (nor dropped) that never can: an `after` task, directly or through others, is… | `packages/agent-factory/src/wave/wave-tasks.ts:116-130` |
| [`afterWithout`](#interface-afterWithout) | function | ×1 | ×1 | The `after` of `task` once the pending task `cancelledKey` it names is cancelled: what that one waited for takes its… | `packages/agent-factory/src/wave/wave-tasks.ts:136-149` |
| [`allCancelled`](#interface-allCancelled) | function | ×1 | ×1 | The wave has tasks and every one of them is `cancelled`. | `packages/agent-factory/src/wave/wave-tasks.ts:223-225` |
| [`passedReview`](#interface-passedReview) | function | ×1 | ×1 | What a task that passed goes on with, `merging` or `reviewing`: its last review when that approved, for a task without… | `packages/agent-factory/src/wave/wave-tasks.ts:61-72` |
| [`requireFileList`](#interface-requireFileList) | function | ×1 | ×1 | A task's `files` value, named `where`: an array of non-empty paths, else `invalid`. | `packages/agent-factory/src/wave/wave-tasks.ts:230-233` |
| [`startableKeys`](#interface-startableKeys) | function | ×1 | ×1 | The keys of tasks not yet started (nor dropped) whose stack has passed its review, in declaration order. | `packages/agent-factory/src/wave/wave-tasks.ts:47-54` |
| [`strandedKeys`](#interface-strandedKeys) | function | ×1 | ×1 | The started tasks, neither `done` nor `cancelled`, whose stack holds a `cancelled` task or a key no task has; in… | `packages/agent-factory/src/wave/wave-tasks.ts:97-110` |
| [`TaskRounds`](#interface-TaskRounds) | type | ×0 | ×0 | The current round of each started task by wave task key; a key missing or null means it is not known. | `packages/agent-factory/src/wave/wave-tasks.ts:23` |

<a id="interface-TaskStates"></a>

**`TaskStates`** · `packages/agent-factory/src/wave/wave-tasks.ts:20` · type · ×5 files · ×19 uses

```ts
export type TaskStates
```

Task states by wave task key; a key missing or null means no state is known yet.

<a id="interface-openConflict"></a>

**`openConflict`** · `packages/agent-factory/src/wave/wave-tasks.ts:38-41` · function · ×5 files · ×6 uses

```ts
export function openConflict(fold: WaveFold, states: TaskStates): WaveConflict | null
```

The conflict whose task is neither done nor cancelled; null: none.

<a id="interface-startsTasks"></a>

**`startsTasks`** · `packages/agent-factory/src/wave/wave-tasks.ts:44` · constant · ×5 files · ×7 uses

```ts
export const startsTasks
```

Whether the wave starts its tasks now: building, or orchestrating (the orchestrator's tasks start while it writes the next).

<a id="interface-stackOf"></a>

**`stackOf`** · `packages/agent-factory/src/wave/wave-tasks.ts:78-94` · function · ×4 files · ×4 uses

```ts
export function stackOf(fold: WaveFold, key: string, states: TaskStates): string[]
```

The stack of the task `key`: the tasks it reaches through `after`, transitively, that are not `done`, predecessors
first. The walk stops at a `done` task; a key no task has is part of the stack. A cycle (hand-edited log) ends the walk.

<a id="interface-isOpenTask"></a>

**`isOpenTask`** · `packages/agent-factory/src/wave/wave-tasks.ts:32-35` · function · ×3 files · ×3 uses

```ts
export function isOpenTask(task: FoldedTask, states: TaskStates): boolean
```

Whether the task may still change files: neither `done` nor `cancelled`.

<a id="interface-standstillOf"></a>

**`standstillOf`** · `packages/agent-factory/src/wave/wave-tasks.ts:184-214` · function · ×3 files · ×3 uses

```ts
export function standstillOf(fold: WaveFold, states: TaskStates, views: ReadonlyMap<string, TaskView>, hasOpenQuestion: boolean): StandstillJudgement | null
```

Whether the wave stands still, and why: it builds, nothing of it runs or can start, and nobody was asked.
`views`: its started tasks by key. `hasOpenQuestion`: its orchestrator's own question is open, with or without a default.
- What the wave's runner moves on by itself is no standstill: a task stacked on a cancelled one, which it cancels, and
  one blocked on a lost engine, for which it blocks the wave

<a id="interface-validateTaskSpecs"></a>

**`validateTaskSpecs`** · `packages/agent-factory/src/wave/wave-tasks.ts:240-267` · function · ×3 files · ×5 uses

```ts
export function validateTaskSpecs(raw: unknown, existing: readonly { key: string; after?: readonly string[] }[] = []): WaveTaskEntry[]
```

Checks task specs a wave adds against the keys it has: an object each, unique key of `[A-Za-z0-9._-]+`, non-empty
title, a body (`checkTaskBody`), `after` naming keys of the wave (existing or added), no cycle, `model` one of `WAVE_TIERS` when
given (never a concrete model: the wave's settings name those). Gives each a new task id. Throws a `FactoryError` `invalid`.

<a id="interface-waveTaskState"></a>

**`waveTaskState`** · `packages/agent-factory/src/wave/wave-tasks.ts:26-29` · function · ×3 files · ×8 uses

```ts
export function waveTaskState(task: FoldedTask, states: TaskStates): State | "pending"
```

A wave task's state: `pending` before it started (`cancelled` when dropped), `running` once started but before its first state.

<a id="interface-StandstillJudgement"></a>

**`StandstillJudgement`** · `packages/agent-factory/src/wave/wave-tasks.ts:152` · type · ×2 files · ×3 uses

```ts
export type StandstillJudgement
```

Why a building wave stands still, without the waves that wait for it.

<a id="interface-checkFileOverlaps"></a>

**`checkFileOverlaps`** · `packages/agent-factory/src/wave/wave-tasks.ts:285-299` · function · ×2 files · ×3 uses

```ts
export function checkFileOverlaps(tasks: readonly FilesTask[]): void
```

Refuses tasks that may change the same file in parallel: two of `tasks` (the wave's open ones, `isOpenTask`) with overlapping
`files` where neither waits for the other through `after`; names every such pair. Throws a `FactoryError` `refused`.

<a id="interface-checkTaskGraph"></a>

**`checkTaskGraph`** · `packages/agent-factory/src/wave/wave-tasks.ts:305-320` · function · ×2 files · ×2 uses

```ts
export function checkTaskGraph(tasks: readonly { key: string; after?: readonly string[] }[]): void
```

Checks that the wave's tasks wait only for other tasks of the wave and not in a cycle; a cycle is named from the
first of `tasks` in it. Throws a `FactoryError` `invalid`.

<a id="interface-readyForReview"></a>

**`readyForReview`** · `packages/agent-factory/src/wave/wave-tasks.ts:217-220` · function · ×2 files · ×4 uses

```ts
export function readyForReview(fold: WaveFold, states: TaskStates): boolean
```

Every task, started or pending, is `done` or `cancelled`, and at least one is `done`.

<a id="interface-unreachableKeys"></a>

**`unreachableKeys`** · `packages/agent-factory/src/wave/wave-tasks.ts:116-130` · function · ×2 files · ×2 uses

```ts
export function unreachableKeys(fold: Pick<WaveFold, "tasks">, states: TaskStates): string[]
```

The keys of tasks not yet started (nor dropped) that never can: an `after` task, directly or through others, is
`cancelled`.

<a id="interface-afterWithout"></a>

**`afterWithout`** · `packages/agent-factory/src/wave/wave-tasks.ts:136-149` · function · ×1 files · ×1 uses

```ts
export function afterWithout(fold: WaveFold, task: FoldedTask, cancelledKey: string, states: TaskStates): string[]
```

The `after` of `task` once the pending task `cancelledKey` it names is cancelled: what that one waited for takes its
place. A cancelled task among those is replaced by what it waited for in turn: it would strand `task`.

<a id="interface-allCancelled"></a>

**`allCancelled`** · `packages/agent-factory/src/wave/wave-tasks.ts:223-225` · function · ×1 files · ×1 uses

```ts
export function allCancelled(fold: WaveFold, states: TaskStates): boolean
```

The wave has tasks and every one of them is `cancelled`.

<a id="interface-passedReview"></a>

**`passedReview`** · `packages/agent-factory/src/wave/wave-tasks.ts:61-72` · function · ×1 files · ×1 uses

```ts
export function passedReview(fold: WaveFold, task: FoldedTask, states: TaskStates, rounds?: TaskRounds): WaveTaskReview | WaveTaskPass | null
```

What a task that passed goes on with, `merging` or `reviewing`: its last review when that approved, for a task without
a review of its own its last `task_pass`; else null. With `rounds`, one of an earlier round than the task's current one
does not count: its tree is outdated.

<a id="interface-requireFileList"></a>

**`requireFileList`** · `packages/agent-factory/src/wave/wave-tasks.ts:230-233` · function · ×1 files · ×1 uses

```ts
export function requireFileList(files: unknown, where: string): void
```

A task's `files` value, named `where`: an array of non-empty paths, else `invalid`.

<a id="interface-startableKeys"></a>

**`startableKeys`** · `packages/agent-factory/src/wave/wave-tasks.ts:47-54` · function · ×1 files · ×1 uses

```ts
export function startableKeys(fold: WaveFold, states: TaskStates, rounds?: TaskRounds): string[]
```

The keys of tasks not yet started (nor dropped) whose stack has passed its review, in declaration order.

<a id="interface-strandedKeys"></a>

**`strandedKeys`** · `packages/agent-factory/src/wave/wave-tasks.ts:97-110` · function · ×1 files · ×1 uses

```ts
export function strandedKeys(fold: WaveFold, states: TaskStates): string[]
```

The started tasks, neither `done` nor `cancelled`, whose stack holds a `cancelled` task or a key no task has; in declaration order.

<a id="interface-TaskRounds"></a>

**`TaskRounds`** · `packages/agent-factory/src/wave/wave-tasks.ts:23` · type · ×0 files · ×0 uses

```ts
export type TaskRounds
```

The current round of each started task by wave task key; a key missing or null means it is not known.
