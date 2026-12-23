# `packages/agent-factory/src/wave/wave-tasks.ts`

A wave's tasks: when each may start (from the wave's fold and its tasks' states) and the checks of the task specs a…

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/commitmsg.ts`](../task/commitmsg.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/task/task-shape.ts`](../task/task-shape.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)

## Imported by

- [`packages/agent-factory/src/plan/plan-points.ts`](../plan/plan-points.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](review-each.ts.md)
- [`packages/agent-factory/src/wave/wave-build.ts`](wave-build.ts.md)
- [`packages/agent-factory/src/wave/wave-declare.ts`](wave-declare.ts.md)
- [`packages/agent-factory/src/wave/wave-fixes.ts`](wave-fixes.ts.md)
- [`packages/agent-factory/src/wave/wave-task-start.ts`](wave-task-start.ts.md)
- [`packages/agent-factory/src/wave/wave-update.ts`](wave-update.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](wave-views.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TaskStates`](#interface-TaskStates) | type | ×5 | ×11 | Task states by wave task key; a key missing or null means no state is known yet. | `packages/agent-factory/src/wave/wave-tasks.ts:18` |
| [`stackOf`](#interface-stackOf) | function | ×4 | ×4 | The stack of the task `key`: the tasks it reaches through `after`, transitively, that are not `done`, predecessors… | `packages/agent-factory/src/wave/wave-tasks.ts:51-67` |
| [`validateTaskSpecs`](#interface-validateTaskSpecs) | function | ×3 | ×5 | Checks task specs a wave adds against the keys it has: an object each, unique key of `[A-Za-z0-9._-]+`, non-empty… | `packages/agent-factory/src/wave/wave-tasks.ts:139-167` |
| [`waveTaskState`](#interface-waveTaskState) | function | ×3 | ×7 | A wave task's state: `pending` before it started (`cancelled` when dropped), `running` once started but before its… | `packages/agent-factory/src/wave/wave-tasks.ts:21-24` |
| [`startsTasks`](#interface-startsTasks) | constant | ×2 | ×2 | Whether the wave starts its tasks now: building, or orchestrating (the orchestrator's tasks start while it writes the… | `packages/agent-factory/src/wave/wave-tasks.ts:27` |
| [`stuckKeys`](#interface-stuckKeys) | function | ×2 | ×2 | The keys of the tasks that can never start while nothing else can move the wave: no task can start and no started task… | `packages/agent-factory/src/wave/wave-tasks.ts:110-119` |
| [`allCancelled`](#interface-allCancelled) | function | ×1 | ×1 | The wave has tasks and every one of them is `cancelled`. | `packages/agent-factory/src/wave/wave-tasks.ts:128-130` |
| [`checkFileOverlaps`](#interface-checkFileOverlaps) | function | ×1 | ×2 | Refuses tasks that may change the same file in parallel: two tasks of `tasks` (the whole wave) with overlapping `files`… | `packages/agent-factory/src/wave/wave-tasks.ts:185-199` |
| [`checkTaskGraph`](#interface-checkTaskGraph) | function | ×1 | ×1 | Checks that the wave's tasks wait only for other tasks of the wave and not in a cycle; a cycle is named from the first… | `packages/agent-factory/src/wave/wave-tasks.ts:205-220` |
| [`passedReview`](#interface-passedReview) | function | ×1 | ×1 | The approved review of a task that passed its review: `merging` or `reviewing`, its last review approved; else null. | `packages/agent-factory/src/wave/wave-tasks.ts:40-45` |
| [`readyForReview`](#interface-readyForReview) | function | ×1 | ×1 | Every task, started or pending, is `done` or `cancelled`, and at least one is `done`. | `packages/agent-factory/src/wave/wave-tasks.ts:122-125` |
| [`startableKeys`](#interface-startableKeys) | function | ×1 | ×1 | The keys of tasks not yet started (nor dropped) whose stack has passed its review, in declaration order. | `packages/agent-factory/src/wave/wave-tasks.ts:30-37` |
| [`strandedKeys`](#interface-strandedKeys) | function | ×1 | ×1 | The started tasks, neither `done` nor `cancelled`, whose stack holds a `cancelled` task or a key no task has; in… | `packages/agent-factory/src/wave/wave-tasks.ts:70-83` |
| [`unreachableKeys`](#interface-unreachableKeys) | function | ×1 | ×1 | The keys of tasks not yet started (nor dropped) that never can: an `after` task, directly or through others, is… | `packages/agent-factory/src/wave/wave-tasks.ts:89-103` |

<a id="interface-TaskStates"></a>

**`TaskStates`** · `packages/agent-factory/src/wave/wave-tasks.ts:18` · type · ×5 files · ×11 uses

```ts
export type TaskStates
```

Task states by wave task key; a key missing or null means no state is known yet.

<a id="interface-stackOf"></a>

**`stackOf`** · `packages/agent-factory/src/wave/wave-tasks.ts:51-67` · function · ×4 files · ×4 uses

```ts
export function stackOf(fold: WaveFold, key: string, states: TaskStates): string[]
```

The stack of the task `key`: the tasks it reaches through `after`, transitively, that are not `done`, predecessors
first. The walk stops at a `done` task; a key no task has is part of the stack. A cycle (hand-edited log) ends the walk.

<a id="interface-validateTaskSpecs"></a>

**`validateTaskSpecs`** · `packages/agent-factory/src/wave/wave-tasks.ts:139-167` · function · ×3 files · ×5 uses

```ts
export function validateTaskSpecs(raw: unknown, existing: readonly { key: string; after?: readonly string[] }[] = []): WaveTaskEntry[]
```

Checks task specs a wave adds against the keys it has: an object each, unique key of `[A-Za-z0-9._-]+`, non-empty
title, a body (`checkTaskBody`), `after` naming keys of the wave (existing or added), no cycle, `model` one of `WAVE_TIERS` when
given (never a concrete model: the wave's settings name those). Gives each a new task id. Throws a `FactoryError` `invalid`.

<a id="interface-waveTaskState"></a>

**`waveTaskState`** · `packages/agent-factory/src/wave/wave-tasks.ts:21-24` · function · ×3 files · ×7 uses

```ts
export function waveTaskState(task: FoldedTask, states: TaskStates): State | "pending"
```

A wave task's state: `pending` before it started (`cancelled` when dropped), `running` once started but before its first state.

<a id="interface-startsTasks"></a>

**`startsTasks`** · `packages/agent-factory/src/wave/wave-tasks.ts:27` · constant · ×2 files · ×2 uses

```ts
export const startsTasks
```

Whether the wave starts its tasks now: building, or orchestrating (the orchestrator's tasks start while it writes the next).

<a id="interface-stuckKeys"></a>

**`stuckKeys`** · `packages/agent-factory/src/wave/wave-tasks.ts:110-119` · function · ×2 files · ×2 uses

```ts
export function stuckKeys(fold: WaveFold, states: TaskStates): string[]
```

The keys of the tasks that can never start while nothing else can move the wave: no task can start and no started
task is active (every one rests). Empty otherwise. A `building` wave with such keys waits for the supervisor
(`waves.cancel`, or `waves.add`, which drops them): it needs attention and its runner rests.

<a id="interface-allCancelled"></a>

**`allCancelled`** · `packages/agent-factory/src/wave/wave-tasks.ts:128-130` · function · ×1 files · ×1 uses

```ts
export function allCancelled(fold: WaveFold, states: TaskStates): boolean
```

The wave has tasks and every one of them is `cancelled`.

<a id="interface-checkFileOverlaps"></a>

**`checkFileOverlaps`** · `packages/agent-factory/src/wave/wave-tasks.ts:185-199` · function · ×1 files · ×2 uses

```ts
export function checkFileOverlaps(tasks: readonly FilesTask[]): void
```

Refuses tasks that may change the same file in parallel: two tasks of `tasks` (the whole wave) with overlapping
`files` where neither waits for the other through `after`; names every such pair. Throws a `FactoryError` `refused`.

<a id="interface-checkTaskGraph"></a>

**`checkTaskGraph`** · `packages/agent-factory/src/wave/wave-tasks.ts:205-220` · function · ×1 files · ×1 uses

```ts
export function checkTaskGraph(tasks: readonly { key: string; after?: readonly string[] }[]): void
```

Checks that the wave's tasks wait only for other tasks of the wave and not in a cycle; a cycle is named from the
first of `tasks` in it. Throws a `FactoryError` `invalid`.

<a id="interface-passedReview"></a>

**`passedReview`** · `packages/agent-factory/src/wave/wave-tasks.ts:40-45` · function · ×1 files · ×1 uses

```ts
export function passedReview(fold: WaveFold, task: FoldedTask, states: TaskStates): WaveTaskReview | null
```

The approved review of a task that passed its review: `merging` or `reviewing`, its last review approved; else null.

<a id="interface-readyForReview"></a>

**`readyForReview`** · `packages/agent-factory/src/wave/wave-tasks.ts:122-125` · function · ×1 files · ×1 uses

```ts
export function readyForReview(fold: WaveFold, states: TaskStates): boolean
```

Every task, started or pending, is `done` or `cancelled`, and at least one is `done`.

<a id="interface-startableKeys"></a>

**`startableKeys`** · `packages/agent-factory/src/wave/wave-tasks.ts:30-37` · function · ×1 files · ×1 uses

```ts
export function startableKeys(fold: WaveFold, states: TaskStates): string[]
```

The keys of tasks not yet started (nor dropped) whose stack has passed its review, in declaration order.

<a id="interface-strandedKeys"></a>

**`strandedKeys`** · `packages/agent-factory/src/wave/wave-tasks.ts:70-83` · function · ×1 files · ×1 uses

```ts
export function strandedKeys(fold: WaveFold, states: TaskStates): string[]
```

The started tasks, neither `done` nor `cancelled`, whose stack holds a `cancelled` task or a key no task has; in declaration order.

<a id="interface-unreachableKeys"></a>

**`unreachableKeys`** · `packages/agent-factory/src/wave/wave-tasks.ts:89-103` · function · ×1 files · ×1 uses

```ts
export function unreachableKeys(fold: WaveFold, states: TaskStates): string[]
```

The keys of tasks not yet started (nor dropped) that never can: an `after` task, directly or through others, is
`cancelled`.
